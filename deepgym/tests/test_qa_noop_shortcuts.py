"""A zero-reward control must exercise a different graded outcome from the starting state."""

import json
import sys
from pathlib import Path

import pytest

from deepgym.cli import main
from deepgym.core import DeepGym
from deepgym.factory.approval import APPROVAL_FILE, approval_check
from deepgym.factory.scaffold import Kind, scaffold
from deepgym.qa import QAOptions, run_qa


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
