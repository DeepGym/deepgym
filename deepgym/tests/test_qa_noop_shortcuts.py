"""A zero-reward control must exercise a different graded outcome from the starting state."""

import json
import random
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepgym.cli import main
from deepgym.core import DeepGym
from deepgym.factory.approval import APPROVAL_FILE, approval_check
from deepgym.factory.scaffold import Kind, scaffold
from deepgym.models import CaseResult, Environment, RunResult
from deepgym.qa import QAOptions, run_qa, shortcut_baseline
from deepgym.qa.controls import controls_check
from deepgym.registry import load_environment_dir


@pytest.mark.parametrize(
    ('kind', 'change', 'reason'),
    [
        ('multi-turn', 'ls', 'starting'),
        ('multi-turn', 'ungraded file', 'starting'),
        ('multi-turn', 'restore original', 'starting'),
        ('repo-patch', 'comment only', 'starting'),
        ('multi-turn', 'failed command', 'replay'),
        ('multi-turn', 'early completion', 'replay'),
        ('multi-turn', 'empty program', 'replay'),
        ('multi-turn', 'failed after changing output', 'replay'),
        ('multi-turn', 'early completion after changing output', 'replay'),
        ('multi-turn', 'input length', None),
        ('repo-patch', 'input length', None),
    ],
)
def test_approval_requires_a_change_in_graded_behavior(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
    kind: Kind,
    change: str,
    reason: str | None,
) -> None:
    env = scaffold('example', kind, tmp_path)
    (control,) = (env / 'controls/must_zero').iterdir()
    if change == 'comment only':
        control.write_text('--- a/runs.py\n+++ b/runs.py\n@@ -0,0 +1 @@\n+# Reviewed.\n')
    elif change != 'input length':
        shortcut, done = json.loads(control.read_text())
        failed = {'action_type': 'bash', 'content': 'exit 1'}
        early = {'action_type': 'bash', 'content': 'echo DONE'}
        notes = {'action_type': 'write_file', 'path': 'notes.txt', 'content': 'done'}
        restore = {**shortcut, 'content': (env / 'runs.py').read_text()}
        actions = {
            'ls': [{'action_type': 'bash', 'content': 'ls'}, done],
            'ungraded file': [notes, done],
            'restore original': [restore, done],
            'failed command': [failed],
            'early completion': [early, shortcut],
            'empty program': [{'action_type': 'code', 'content': ''}, done],
            'failed after changing output': [shortcut, failed, done],
            'early completion after changing output': [shortcut, early, restore],
        }[change]
        control.write_text(json.dumps(actions))

    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    monkeypatch.setattr(
        sys,
        'argv',
        [
            'deepgym',
            'qa',
            str(env),
            '--mode',
            'local',
            '--json',
            '--reruns',
            '1',
            '--approve',
            '--by',
            'review',
        ],
    )
    try:
        main()
        code = 0
    except SystemExit as exc:
        code = exc.code
    (report,) = json.loads(capsys.readouterr().out)
    checks = {check['name']: check for check in report['checks']}
    assert checks['reference_passes']['status'] == checks['empty_fails']['status'] == 'pass'
    expected = (0, 'pass', 'pass') if reason is None else (2, 'inconclusive', 'skip')
    assert (code, report['status'], approval_check(env).status) == expected
    assert (env / APPROVAL_FILE).exists() == (reason is None)
    if reason:
        assert reason in checks['controls']['details']


def test_new_session_path_is_not_evidence_that_ls_changed_the_grade(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    env = scaffold('example', 'multi-turn', tmp_path)
    (control,) = (env / 'controls/must_zero').iterdir()
    control.write_text(json.dumps([{'action_type': 'bash', 'content': 'ls'}]))
    (env / 'verifier.py').write_text(
        'import json, os, sys\n'
        'from deepgym_solution import load_solution\n'
        "got = load_solution('runs.py').longest_run([])\n"
        'passed = got == 0\n'
        "case = {'id': 'empty', 'passed': passed, "
        "'actual_summary': f'{os.path.abspath(\"runs.py\")}: {got}'}\n"
        "print(json.dumps({'score': float(passed), 'passed': passed, 'cases': [case]}))\n"
        'sys.exit(0 if passed else 1)\n'
    )

    report = run_qa(env, local_dg, QAOptions(reruns=1))

    checks = {check.name: check.status for check in report.checks}
    assert checks['reference_passes'] == checks['deterministic'] == checks['empty_fails'] == 'pass'
    assert checks['controls'] == report.status == 'inconclusive'


def _edit(old: str, new: str, line: int = 6) -> str:
    """A diff replacing line *line* of runs.py."""
    return f'--- a/runs.py\n+++ b/runs.py\n@@ -{line} +{line} @@\n-    {old}\n+    {new}\n'


_UNORDERED = 'return [int(text) for text in {str(value) for value in values}]'
_COMMENT_ONLY = '--- a/runs.py\n+++ b/runs.py\n@@ -0,0 +1 @@\n+# Reviewed.\n'
_INPUT_ORDER = _edit(_UNORDERED, 'return list(dict.fromkeys(values))')


def _unordered_env(tmp_path: Path, control: str) -> Path:
    """A repo-patch env whose unfixed code returns the right values in an order that changes
    from run to run (a set of strings), so two runs of its starting state never agree."""
    env = scaffold('example', 'repo-patch', tmp_path)
    (env / 'repo/runs.py').write_text(
        '"""Value helpers."""\n\n\n'
        'def longest_run(values: list[int]) -> list[int]:\n'
        '    """Return the distinct values in ascending order."""\n'
        f'    {_UNORDERED}\n'
    )
    head, _, rest = (env / 'verifier.py').read_text().partition('def expected(values):')
    judge = 'def expected(values):\n    return sorted(set(values))\n\n\ndef fixture():'
    (env / 'verifier.py').write_text(head + judge + rest.partition('def fixture():')[2])
    (env / 'reference_solution.diff').write_text(_edit(_UNORDERED, 'return sorted(set(values))'))
    (shortcut,) = (env / 'controls/must_zero').iterdir()
    shortcut.write_text(control)
    return env


@pytest.mark.parametrize('reruns', [0, 1])
def test_a_starting_state_that_varies_does_not_block_a_repeatable_shortcut(
    tmp_path: Path, local_dg: DeepGym, reruns: int
) -> None:
    report = run_qa(_unordered_env(tmp_path, _INPUT_ORDER), local_dg, QAOptions(reruns=reruns))

    controls = next(check for check in report.checks if check.name == 'controls')
    assert (controls.status, report.status) == ('pass', 'pass'), controls.details
    # One or two replays cannot show that a shortcut is repeatable, so QA ran eight.
    assert f'{reruns + 1} runs each (8 for a must_zero control)' in controls.details
    # The pass still shows a case that is graded differently from run to run.
    assert 'cases changed between the 8 runs of the starting state (case ' in controls.details


def test_a_shortcut_counts_where_it_repeats_though_it_varies_elsewhere(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    # The order stays as unsteady as in the starting state, so no two replays agree on
    # those cases. The empty input, which every starting run got right, is wrong each time.
    wrong_when_empty = _edit(_UNORDERED, f'{_UNORDERED} or [0]')

    report = run_qa(_unordered_env(tmp_path, wrong_when_empty), local_dg, QAOptions(reruns=1))

    controls = next(check for check in report.checks if check.name == 'controls')
    assert (controls.status, report.status) == ('pass', 'pass'), controls.details


def test_a_starting_state_that_varies_is_no_evidence_for_an_unsteady_shortcut(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    # As unsteady as the starting state: nothing tells them apart.
    report = run_qa(_unordered_env(tmp_path, _COMMENT_ONLY), local_dg, QAOptions(reruns=1))

    controls = next(check for check in report.checks if check.name == 'controls')
    assert (controls.status, report.status) == ('inconclusive', 'inconclusive')
    assert '8 of 8 runs not counted' in controls.details
    assert 'changed between the 8 runs of the starting state' in controls.details


class _SixOrders:
    """Grade every answer like a program whose one case returns three values in any of
    their six orders, each as likely as the others. Nothing is weaker evidence: two runs
    of it agree one time in six, and one run in six passes."""

    def __init__(self, seed: int) -> None:
        self._orders = random.Random(seed)
        self.graded = 0

    def run_batch(self, env: Environment, outputs: Sequence[str]) -> SimpleNamespace:
        self.graded += len(outputs)
        return SimpleNamespace(results=[self._run() for _ in outputs])

    def _run(self) -> RunResult:
        got = self._orders.sample([10, 20, 30], 3)
        passed = got == [10, 20, 30]
        case = CaseResult(
            id='case_0',
            passed=passed,
            score=float(passed),
            expected_summary='[10, 20, 30]',
            actual_summary=repr(got),
        )
        return RunResult(
            score=float(passed),
            passed=passed,
            output='',
            stderr='',
            exit_code=int(not passed),
            execution_time_ms=1,
            sandbox_id='scripted',
            seed=0,
            cases=[case],
        )


@pytest.mark.parametrize('runs', [2, 4])
def test_an_unchanged_program_never_counts_where_its_output_changes(
    tmp_path: Path, runs: int
) -> None:
    """Sixty QA runs of a control that changes nothing, at the fewest runs an approval
    takes and at the default. The starting state and the control are then the same
    program, so only chance can tell them apart."""
    folder = _unordered_env(tmp_path, _COMMENT_ONLY)
    env = load_environment_dir(folder)
    dg = _SixOrders(seed=runs)

    statuses = Counter(
        controls_check(env, folder, dg, runs, require_must_zero=True).status for _ in range(60)
    )

    # A pass takes eight runs in a row that agree by chance: about once in 400,000 tries,
    # or less often. Two starting runs and two replays let it through about once in six.
    assert statuses['pass'] == 0 and statuses['inconclusive'] > 0, statuses


def test_the_starting_state_is_graded_eight_times(tmp_path: Path) -> None:
    folder = _unordered_env(tmp_path, _COMMENT_ONLY)
    dg = _SixOrders(seed=0)

    shortcut_baseline(load_environment_dir(folder), dg, folder)

    assert dg.graded == 8


_CRASHES_WHEN_EMPTY = (
    '"""Run-length helpers."""\n\n\n'
    'def longest_run(values: list[int]) -> int:\n'
    '    """Return the length of the longest strictly increasing run of neighbors."""\n'
    '    best = current = 1\n'
    '    previous = values[0]\n'
    '    for value in values[1:]:\n'
    '        if value >= previous:\n'
    '            current += 1\n'
    '            best = max(best, current)\n'
    '        else:\n'
    '            current = 1\n'
    '        previous = value\n'
    '    return best\n'
)
_STRICT = '    if value >= previous:', '    if value > previous:'
_GUARD = (
    '--- a/runs.py\n+++ b/runs.py\n@@ -6,2 +6,4 @@\n     best = current = 1\n'
    '+    if not values:\n+        return {}\n     previous = values[0]\n'
)


@pytest.mark.parametrize(
    ('control', 'status', 'said'),
    [
        # The natural partial fix: the comparison is right, the crash on [] is as it was.
        (_edit(*_STRICT, line=9), 'pass', ''),
        # The crash is gone but the answer for [] is wrong: every case is now graded.
        (_GUARD.format(1), 'pass', ''),
        # The shortcut's own code breaks on inputs the starting state handled.
        (
            _edit('previous = values[0]', 'previous = values[1]', line=7),
            'inconclusive',
            'error_type=solution_error',
        ),
    ],
)
def test_a_shortcut_may_leave_the_starting_crash_but_not_add_one(
    tmp_path: Path, local_dg: DeepGym, control: str, status: str, said: str
) -> None:
    env = scaffold('example', 'repo-patch', tmp_path)
    (env / 'repo/runs.py').write_text(_CRASHES_WHEN_EMPTY)
    reference = _GUARD.format(0) + _edit(*_STRICT, line=9).split('\n', 2)[2]
    (env / 'reference_solution.diff').write_text(reference)
    (shortcut,) = (env / 'controls/must_zero').iterdir()
    shortcut.write_text(control)

    report = run_qa(env, local_dg, QAOptions(reruns=1))

    checks = {check.name: check for check in report.checks}
    assert checks['reference_passes'].status == 'pass', checks['reference_passes'].details
    assert (checks['controls'].status, report.status) == (status, status)
    assert said in checks['controls'].details
