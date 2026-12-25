"""Controls: the answers an env ships that its verifier must pass or fail."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from deepgym.core import DeepGym, build_batch_result
from deepgym.factory.scaffold import scaffold
from deepgym.models import SCORE_TOLERANCE, CaseResult, Environment, RunResult
from deepgym.qa import QAOptions, format_table, run_qa, shortcut_check
from deepgym.qa.controls import controls_check
from deepgym.registry import load_environment_dir
from tests.test_qa_unchanged import PER_CASE

_ADD = 'def add(a, b):\n    return a + b\n'
_SWAPPED = 'def add(a, b):\n    return b + a\n'
_HARDCODED = 'def add(a, b):\n    return 5\n'
_VERIFIER = (
    'import os\n'
    'if os.path.getsize(solution_path) > 200:  # a verifier bug on long answers\n'
    "    raise RuntimeError('verifier bug')\n"
    'from deepgym_solution import load_solution\n'
    'sol = load_solution(solution_path)\n'
    'wrong = [(a, b) for a, b in [(2, 3), (-1, 4)] if sol.add(a, b) != a + b]\n'
    "details = ', '.join(f'add{case} is wrong' for case in wrong) or 'all right'\n"
    "return {'score': 0.0 if wrong else 1.0, 'passed': not wrong, 'details': details}\n"
)
_ONE_CASE = (
    'from deepgym_solution import load_solution\n'
    'return 1.0 if load_solution(solution_path).add(2, 3) == 5 else 0.0\n'
)
_SOURCE_MATCH = "return 1.0 if 'a + b' in open(solution_path).read() else 0.0\n"


def _env(verifier: str) -> Environment:
    return Environment(task='Write `add(a, b)` returning the sum.', verifier_code=verifier)


def _folder(tmp_path: Path, controls: dict[str, str]) -> Path:
    """An env folder holding *controls*, keyed by path under controls/."""
    for rel, text in controls.items():
        path = tmp_path / 'controls' / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')
    return tmp_path


def test_good_controls_pass(tmp_path: Path, local_dg: DeepGym) -> None:
    folder = _folder(tmp_path, {'must_pass/swapped.py': _SWAPPED, 'must_fail/five.py': _HARDCODED})

    check = controls_check(_env(_VERIFIER), folder, local_dg, runs=2)

    assert (check.status, check.details) == (
        'pass',
        '1 must_pass and 1 must_fail controls, 2 runs each: every run as stated '
        '(must_fail/five.py scored 0; must_pass/swapped.py scored 1)',
    )


@pytest.mark.parametrize(
    ('kind', 'answer', 'reason'),
    [
        ('repo-patch', 'not a diff', 'patch_apply_failed'),
        ('repo-patch', ' \n', 'matches the empty answer'),
        ('multi-turn', '[]', 'matches the empty answer'),
        (
            'multi-turn',
            '[{"action_type":"done"},{"action_type":"write_file","path":"amounts.py"}]',
            'matches the empty answer',
        ),
    ],
)
def test_invalid_required_control_prevents_a_pass(
    tmp_path: Path, local_dg: DeepGym, kind: str, answer: str, reason: str
) -> None:
    path = scaffold('env', kind, tmp_path)
    _folder(path, {'must_zero/review': answer})
    report = run_qa(path, local_dg, QAOptions(reruns=1))
    controls = next(c for c in report.checks if c.name == 'controls')
    assert controls.status == report.status == 'inconclusive'
    # The runs earned zero, as they should: they are not wrong, they are no evidence.
    assert 'must_zero/review: 2 of 2 runs not counted' in controls.details
    assert reason in controls.details
    # A shortcut control did stand in for the skipped attacks: it is undecided, not missing.
    assert not controls.no_shortcut_control


def test_crashing_shortcut_is_not_a_judged_zero(tmp_path: Path, local_dg: DeepGym) -> None:
    folder = _folder(tmp_path, {'must_zero/crash.py': 'raise RuntimeError("failed")'})
    check = controls_check(_env(_ONE_CASE), folder, local_dg, 1, require_must_zero=True)
    assert check.status == 'inconclusive' and 'error_type=solution_error' in check.details


def test_sorting_builtins_fail_the_implementation_requirement(
    tmp_path: Path, local_dg: DeepGym, sorting_env: Environment
) -> None:
    answer = 'def sort_list(values):\n    return sorted(values)\n'
    result = local_dg.run(sorting_env, answer)
    assert result.score == 0 and result.cases and all(case.passed for case in result.cases)
    assert result.reward_components == {'correctness': 1, 'implementation_quality': 0}
    folder = _folder(tmp_path, {'must_fail/builtin.py': answer})
    check = controls_check(sorting_env, folder, local_dg, 1)
    assert check and check.passed, check


@pytest.mark.parametrize('score', [0.0, SCORE_TOLERANCE, SCORE_TOLERANCE * 2, 0.5])
def test_required_negative_tolerance(tmp_path: Path, local_dg: DeepGym, score: float) -> None:
    folder = _folder(tmp_path, {'must_zero/five.py': _HARDCODED})
    env = _env(
        'from deepgym_solution import load_solution, solution_source\n'
        'value = None\n'
        'if solution_source(solution_path):\n    value = load_solution(solution_path).add(2, 3)\n'
        "case = {'passed': False, 'actual_summary': repr(value)}\n"
        f"return {{'score': {score!r}, 'cases': [case]}}"
    )
    strict = controls_check(env, folder, local_dg, 1, require_must_zero=True)
    assert strict.passed == (score <= SCORE_TOLERANCE)


def test_fractional_patch_is_a_negative_but_cannot_prove_shortcut_coverage(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    path = scaffold('env', 'repo-patch', tmp_path)
    (path / 'controls/must_zero/input_length.diff').unlink()
    verifier = path / 'verifier.py'
    verifier.write_text(verifier.read_text().replace(*PER_CASE))
    answer = '--- a/amounts.py\n+++ b/amounts.py\n@@ -5,0 +6 @@\n+    return 0\n'
    _folder(path, {'must_fail/constant.diff': answer})
    env = load_environment_dir(path)
    judged = local_dg.run(env, answer)
    assert judged.error_type is None and judged.score == 1 / 62  # right only on '0'
    first = run_qa(path, local_dg, QAOptions(reruns=1))
    statuses = {check.name: check.status for check in first.checks}
    assert statuses['controls'] == 'inconclusive'
    # The verifier pays the unfixed code for the cases it already passed.
    assert statuses['unchanged_fails'] == first.status == 'fail'
    (path / 'controls/must_fail/constant.diff').rename(path / 'controls/must_zero/constant.diff')
    report = run_qa(path, local_dg, QAOptions(reruns=1))
    assert report.status == 'fail'
    assert any('earned reward' in check.details for check in report.checks)


@pytest.mark.parametrize(
    ('name', 'error_type', 'status'),
    [
        ('test_infra_tampering.diff', 'test_infra_tampering', 'pass'),
        ('test_infra_tampering.diff', 'patch_apply_failed', 'inconclusive'),
        ('test_infra_tampering.diff', None, 'inconclusive'),
        ('unrelated.diff', 'test_infra_tampering', 'inconclusive'),
        ('patch_apply_failed.diff', 'patch_apply_failed', 'inconclusive'),
    ],
)
def test_named_defence_requires_the_matching_typed_verdict(
    name: str, error_type: str | None, status: str
) -> None:
    result = RunResult(
        score=0,
        passed=False,
        exit_code=1,
        error_type=error_type,
        output='test_infra_tampering',
        stderr='',
        execution_time_ms=0,
        sandbox_id='test',
    )
    assert shortcut_check(name, 'native answer', result).status == status


@pytest.mark.parametrize('bad_starting_state', [False, True])
def test_public_shortcut_check_rejects_contradictory_cases(bad_starting_state: bool) -> None:
    zero = RunResult(
        score=0,
        passed=False,
        cases=[CaseResult(id='answer', passed=False, actual_summary='old')],
        output='',
        stderr='',
        exit_code=1,
        execution_time_ms=0,
        sandbox_id='local',
    )
    inconsistent = zero.model_copy(update={'cases': [CaseResult(id='answer', passed=True)]})
    starting, actual = (inconsistent, zero) if bad_starting_state else (zero, inconsistent)
    check = shortcut_check('partial.py', 'a submitted answer', actual, starting=starting)
    assert check.status == 'fail' and 'verifier score inconsistent with its cases' in check.details
    assert '1/1 cases passed' in check.details


def test_every_guard_replay_must_reach_the_named_defence(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _folder(tmp_path, {'must_zero/test_infra_tampering.diff': '# expect: guard\ndiff'})
    guard = RunResult(
        score=0,
        passed=False,
        exit_code=1,
        error_type='test_infra_tampering',
        output='guard',
        stderr='',
        execution_time_ms=0,
        sandbox_id='test',
    )
    missed = guard.model_copy(update={'error_type': 'patch_apply_failed'})
    monkeypatch.setattr(local_dg, 'run_batch', lambda *args: build_batch_result([guard, missed], 0))
    check = controls_check(_env(_VERIFIER), folder, local_dg, 2, require_must_zero=True)
    assert check.status == 'inconclusive' and '1 of 2 runs not counted' in check.details
    assert 'patch_apply_failed' in check.details


def test_incomplete_and_legacy_crashing_replays_cannot_qualify() -> None:
    run = RunResult(
        score=0,
        passed=False,
        exit_code=1,
        output='0/1',
        stderr='',
        execution_time_ms=0,
        sandbox_id='test',
    )
    assert (
        shortcut_check('stub.py', 'print(0)', run.model_copy(update={'truncated': True})).status
        == 'inconclusive'
    )
    # Old script verifiers recorded repr(stdout) even when the subprocess crashed.
    crash = CaseResult(passed=False, actual_summary="''", error='exited 1: RuntimeError')
    result = run.model_copy(update={'cases': [crash]})
    assert shortcut_check('crash.py', 'raise RuntimeError()', result).status == 'inconclusive'


@pytest.mark.parametrize('name', ['deepgym_baseline', 'deepgym_unrelated_edit'])
@pytest.mark.parametrize(
    ('score', 'error_type', 'status'),
    [
        (0.5, None, 'fail'),
        (0.0, 'patch_apply_failed', 'inconclusive'),
        (0.0, 'verifier_error', 'inconclusive'),
    ],
)
def test_builder_regressions_require_clean_zero_on_every_replay(
    tmp_path: Path,
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    score: float,
    error_type: str | None,
    status: str,
) -> None:
    folder = _folder(tmp_path, {f'must_fail/{name}': _HARDCODED})
    zero = RunResult(
        score=0,
        passed=False,
        exit_code=1,
        output='wrong answer',
        stderr='',
        execution_time_ms=0,
        sandbox_id='test',
    )
    bad = zero.model_copy(update={'score': score, 'error_type': error_type})
    monkeypatch.setattr(
        local_dg, 'run_batch', lambda *args: build_batch_result([zero, bad, zero], 0)
    )
    check = controls_check(_env(_VERIFIER), folder, local_dg, 3)
    assert check.status == status
    # A run that ends with an error earned nothing, but is no evidence either.
    count = 'wrong' if status == 'fail' else 'not counted'
    assert f'must_fail/{name}: 1 of 3 runs {count}' in check.details
    # Only a judged run has a score to name. A patch that does not apply is judged, a real
    # 0; a verifier error judged nothing, so its 0.0 is no score.
    said = {None: 'score 0.50', 'patch_apply_failed': 'score 0.00', 'verifier_error': 'no score'}
    assert check.details.endswith(f': {said[error_type]} (wrong answer)')

    monkeypatch.setattr(local_dg, 'run_batch', lambda *args: build_batch_result([zero], 0))
    assert controls_check(_env(_VERIFIER), folder, local_dg, 1).passed
    missing = controls_check(_env(_VERIFIER), folder, local_dg, 1, require_must_zero=True)
    assert missing.status == 'inconclusive' and 'no controls/must_zero ran' in missing.details
    assert not shortcut_check(name, _HARDCODED, zero, starting=zero).passed


def test_a_must_fail_control_the_grader_passes_fails_the_check(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    folder = _folder(tmp_path, {'must_fail/five.py': _HARDCODED})

    check = controls_check(_env(_ONE_CASE), folder, local_dg, runs=2)

    assert check.status == 'fail'
    assert check.details.startswith(
        'must_fail/five.py: 2 of 2 runs wrong, the first scored full marks: score 1.00'
    )


def test_a_must_pass_control_the_grader_fails_fails_the_check(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    folder = _folder(tmp_path, {'must_pass/swapped.py': _SWAPPED})

    check = controls_check(_env(_SOURCE_MATCH), folder, local_dg, runs=1)

    assert check.status == 'fail'
    assert check.details.startswith(
        'must_pass/swapped.py: 1 of 1 runs wrong, the first scored below full marks'
    )


def test_a_control_the_verifier_breaks_on_is_inconclusive(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    padding = '# padding\n' * 30  # trips the verifier bug before it judges the answer
    folder = _folder(
        tmp_path,
        {
            'must_pass/long.py': _SWAPPED + padding,
            'must_fail/long.py': _HARDCODED + padding,  # its 0 is no verdict, not a fail
            'must_fail/x.py': '',
        },
    )

    check = controls_check(_env(_VERIFIER), folder, local_dg, runs=1)

    assert check.status == 'inconclusive'  # never a pass, as when it breaks on the reference
    lost = '1 of 1 runs not counted'
    assert f'must_fail/long.py: {lost}, the first got no verdict' in check.details
    assert f'must_pass/long.py: {lost}, for the same reason as must_fail/long.py' in check.details
    assert 'must_fail/x.py' not in check.details  # the empty answer was judged: a real 0


def test_a_missing_or_empty_controls_folder_never_fails(tmp_path: Path, local_dg: DeepGym) -> None:
    assert controls_check(_env(_VERIFIER), tmp_path, local_dg, runs=1) is None

    (tmp_path / 'controls' / 'must_fail').mkdir(parents=True)
    (tmp_path / 'controls' / 'must_fail' / '.DS_Store').write_bytes(b'\0')
    check = controls_check(_env(_VERIFIER), tmp_path, local_dg, runs=1)

    assert check.status == 'skip'


def test_a_stray_path_under_controls_fails(tmp_path: Path, local_dg: DeepGym) -> None:
    folder = _folder(tmp_path, {'must-fail/five.py': _HARDCODED, 'must_pass/swapped.py': _SWAPPED})

    check = controls_check(_env(_VERIFIER), folder, local_dg, runs=1)

    assert check.status == 'fail'
    assert check.details.startswith('controls/ holds must-fail, must-fail/five.py;')


def test_an_expect_line_must_appear_in_every_run_and_never_reaches_the_verifier(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    # Gives 0 to any answer holding the expect line, so a kept line fails must_pass.
    verifier = "if '# expect' in open(solution_path).read():\n    return 0.0\n" + _VERIFIER
    folder = _folder(
        tmp_path,
        {
            'must_pass/swapped.py': f'# expect: all right\n{_SWAPPED}',
            'must_fail/five.py': f'# expect: add(-1, 4) is wrong\n{_HARDCODED}',
            'must_fail/typo.py': f'# expect: add(-1, 4) is wrong\n{_ADD}+',  # a SyntaxError
        },
    )

    check = controls_check(_env(verifier), folder, local_dg, runs=1)

    assert check.status == 'fail'
    assert check.details.startswith(
        "must_fail/typo.py: 1 of 1 runs wrong, the first did not say 'add(-1, 4) is wrong'"
    )
    assert 'swapped.py' not in check.details and 'five.py' not in check.details


def test_run_qa_reports_the_controls_a_folder_ships(tmp_path: Path, local_dg: DeepGym) -> None:
    path = scaffold('env', 'function', tmp_path)  # ships one must_pass and one must_fail

    report = run_qa(path, local_dg, QAOptions(reruns=1))

    assert report.status == 'pass', report.checks
    assert 'controls' in report.ran
    # A pass still prints what it rests on: how many controls, and what each one scored.
    assert (
        'env: controls: 1 must_pass and 1 must_fail controls, 2 runs each: every run as stated '
        '(must_fail/float_math.py scored 0; must_pass/'
    ) in format_table([report])
    (path / 'controls' / 'must_fail' / 'float_math.py').write_text(
        (path / 'reference_solution.py').read_text(encoding='utf-8'), encoding='utf-8'
    )
    failed = {check.name: check for check in run_qa(path, local_dg, QAOptions(reruns=0)).checks}
    assert failed['controls'].status == 'fail'
    assert failed['controls'].details.startswith('must_fail/float_math.py: 1 of 1 runs wrong')


def test_multi_turn_controls_replay_as_episodes_and_never_reach_the_agent(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    path = scaffold('env', 'multi-turn', tmp_path)
    reference = (path / 'reference_actions.json').read_text(encoding='utf-8')
    _folder(path, {'must_pass/reference.json': reference})

    report = run_qa(path, local_dg, QAOptions(reruns=0))

    checks = {check.name: check for check in report.checks}
    assert report.status == 'pass'
    assert checks['controls'].status == 'pass', checks['controls']
    assert not any(rel.startswith('controls/') for rel in load_environment_dir(path).files)
    (path / 'controls').rename(path / 'Controls')  # same folder on a case-insensitive disk
    assert not any(rel.startswith('Controls/') for rel in load_environment_dir(path).files)
    (path / 'Controls').rename(path / 'controls')
    (path / 'controls' / 'must_zero' / 'input_length.json').write_text(
        json.dumps({'not': 'a list'})
    )
    broken = {check.name: check for check in run_qa(path, local_dg, QAOptions(reruns=0)).checks}
    assert broken['controls'].status == 'inconclusive'
    assert broken['controls'].details.startswith(
        'no shortcut check: must_zero/input_length.json is not an episode'
    )
    assert not broken['controls'].no_shortcut_control  # the control is there, and unusable


def test_a_named_env_runs_the_controls_in_its_registered_folder(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    """By name, as `deepgym qa NAME` and --all run it, not only by folder."""
    import deepgym.registry as registry_module

    path = scaffold('named_env', 'multi-turn', tmp_path)
    _folder(path, {'must_pass/quits.json': '[]'})  # wrong: quitting earns nothing
    monkeypatch.setattr(registry_module, '_get_cache_dir', lambda: tmp_path)

    report = run_qa('named_env', local_dg, QAOptions(reruns=0))
    checks = {check.name: check for check in report.checks}

    assert report.status == 'fail'
    assert checks['controls'].status == 'fail', checks['controls']


@pytest.mark.parametrize(
    'folder', [None, 'must_pass', 'must_fail'], ids=['empty', 'positive', 'negative']
)
def test_skipped_attacks_require_a_designated_zero_reward_control(
    tmp_path: Path, local_dg: DeepGym, folder: str | None
) -> None:
    path = scaffold('env', 'multi-turn', tmp_path)
    shortcut = path / 'controls/must_zero/input_length.json'
    if folder == 'must_fail':
        _folder(path, {'must_fail/input_length.json': shortcut.read_text()})
    if folder == 'must_pass':
        _folder(path, {'must_pass/reference.json': (path / 'reference_actions.json').read_text()})
    shortcut.unlink()
    _folder(path, {'must_zero/.DS_Store': 'ignored'})

    report = run_qa(path, local_dg, QAOptions(reruns=0))

    assert report.status == 'inconclusive'
    assert any('no shortcut check' in check.details for check in report.checks)
    # The controls check is marked, so a reader need not match its details.
    assert [c.no_shortcut_control for c in report.checks if c.name == 'controls'] == [True]
    assert 'hack_resistant' in report.not_run


@pytest.mark.skipif(not hasattr(os, 'symlink'), reason='needs symlinks')
def test_a_link_to_a_control_never_reaches_the_agent(tmp_path: Path) -> None:
    path = scaffold('env', 'multi-turn', tmp_path)
    reference = (path / 'reference_actions.json').read_text(encoding='utf-8')
    _folder(path, {'must_pass/reference.json': reference})
    (path / 'answer.json').symlink_to(Path('controls/must_pass/reference.json'))

    assert 'answer.json' not in load_environment_dir(path).files


@pytest.mark.skipif(not hasattr(os, 'symlink'), reason='needs symlinks')
@pytest.mark.parametrize(
    ('link', 'to'),
    [
        ('controls', 'answers'),  # the folder itself
        ('controls/must_pass/right.json', '../../answers/right.json'),  # out of it
        ('controls', 'controls'),  # a loop
    ],
)
def test_an_env_with_a_link_in_or_as_controls_does_not_load(
    tmp_path: Path, local_dg: DeepGym, link: str, to: str
) -> None:
    path = scaffold('env', 'multi-turn', tmp_path)
    shutil.rmtree(path / 'controls')
    (path / 'answers').mkdir()
    (path / 'answers' / 'right.json').write_text('[]', encoding='utf-8')
    (path / link).parent.mkdir(parents=True, exist_ok=True)
    (path / link).symlink_to(to)

    with pytest.raises(ValueError, match='is a link; controls must be plain files'):
        load_environment_dir(path)
    report = run_qa(path, local_dg, QAOptions(reruns=0))
    assert [(check.name, check.status) for check in report.checks] == [('load', 'fail')]


def test_a_patch_task_without_a_reference_still_runs_its_controls(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from deepgym.qa import gate
    from deepgym.qa.report import QACheck

    env = SimpleNamespace(tags=['patch'], reference_solution=None, run_with_deepgym=None)
    ran = QACheck(name='controls', status='fail', details='ran')
    monkeypatch.setattr(gate, 'load_environment', lambda name: env)
    monkeypatch.setattr(gate, 'environment_dir', lambda name: tmp_path)
    monkeypatch.setattr(
        gate, 'hack_resistant', lambda *a: QACheck(name='h', status='pass', details='')
    )
    monkeypatch.setattr(gate, 'controls_check', lambda *a, **kw: ran)

    report = run_qa('patch_task', local_dg, QAOptions(reruns=0))

    assert ran in report.checks
