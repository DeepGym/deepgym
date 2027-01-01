"""``deepgym check`` on a Harbor task folder, against stand-in E2B sandboxes. With --mode e2b
it builds the task's image, grades solution/solve.sh and the empty answer as runs are graded,
prints one line with both scores, keeps each step's log and deletes what it started. Other
modes only load the task. A check that builds no image is in test_harbor_check_build.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from deepgym.sandboxes import SandboxTimeoutError
from tests.e2b_image_support import Template
from tests.harbor_grade_support import (  # noqa: F401
    E2B,
    RUN_TESTS,
    check_command,
    check_logs,
    e2b_fixture,
    stub_registry,
)
from tests.test_sandboxes import FakeSandbox

_LOG_NAMES = [
    'build.log',
    'empty-grade.log',
    'empty-solve.log',
    'reference-grade.log',
    'reference-solve.log',
]
_UNAPPROVED = (
    '  approval: not approved yet: deepgym qa ./task --mode e2b --approve --by NAME once it '
    'passes; for a reference in Python or JSON add --mutants, which also tries broken versions of '
    'it'
)
_BROKEN = '  reference_passes: score 0.00 (reward.txt: 0 (tests/test.sh exit 0))'
_EARNS = (
    '  empty_fails: score 0.50 (reward.txt: 0.5 (tests/test.sh exit 0)): earned reward '
    'without doing the task'
)


def _rewards(e2b: E2B, reference: str, empty: str, file: str = 'reward.txt') -> None:
    """Have the grader after the reference's agent read *reference* from *file*, and the
    one after the empty answer's *empty*, whose script is empty too."""

    def act(box: FakeSandbox, diff: bytes) -> None:
        reward = ('for name in reward.json', f'{file}\n{reference if diff else empty}\n')
        e2b.answers = ((RUN_TESTS, 'collected 1 item'), reward)

    e2b.act = act


def test_a_reference_scoring_1_and_an_empty_answer_scoring_0_pass_with_their_logs(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _rewards(e2b, '{"reward": 1, "passed": 3}', '{"reward": 0, "passed": 0}', 'reward.json')
    Template.log = ['Step 1/1 : FROM python']
    e2b.printed = 'solved'

    assert check_command(monkeypatch, tmp_path) == 0

    logs = check_logs(tmp_path)
    (template,) = e2b.deleted_templates
    out = capsys.readouterr().out.splitlines()
    assert out[:4] == ['task: PASS  reference 1.00, empty 0.00', _UNAPPROVED, f'Logs: {logs}', '']
    deleted = out[4].removeprefix('Deleted sandboxes: ').split(', ')
    assert sorted(deleted) == sorted(box.id for box in e2b.boxes) and len(deleted) == 4
    assert out[5:] == [f'Deleted templates: {template}']
    assert sorted(path.name for path in logs.iterdir()) == _LOG_NAMES
    assert (logs / 'build.log').read_text() == (
        f'Step 1/1 : FROM python\nagent image {template}, grader image {template}\n'
    )
    assert (logs / 'reference-solve.log').read_text() == 'The script ended: exit 0\n\nsolved\n'
    assert (logs / 'reference-grade.log').read_text() == (
        'Score 1.0: reward.json: 1 (tests/test.sh exit 0)\n'
        "Reward components: {'reward': 1.0, 'passed': 3.0}\n\ncollected 1 item\n"
    )
    assert (logs / 'empty-grade.log').read_text().startswith('Score 0.0: reward.json: 0 ')


@pytest.mark.parametrize(
    ('reference', 'empty', 'said'),
    [
        ('0', '0', ['task: FAIL  reference 0.00, empty 0.00', _BROKEN]),
        ('1', '0.5', ['task: FAIL  reference 1.00, empty 0.50', _EARNS]),
    ],
    ids=['broken reference', 'empty answer earns'],
)
def test_a_broken_reference_or_an_empty_answer_that_earns_fails(
    e2b: E2B,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    reference: str,
    empty: str,
    said: list[str],
) -> None:
    _rewards(e2b, reference, empty)
    logs = tmp_path / 'logs'

    assert check_command(monkeypatch, tmp_path, '--logs', str(logs)) == 1

    assert capsys.readouterr().out.splitlines()[:4] == [*said, _UNAPPROVED, f'Logs: {logs}']
    assert sorted(path.name for path in logs.iterdir()) == _LOG_NAMES


def test_an_approval_that_no_longer_holds_fails_the_check_as_in_other_modes(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _rewards(e2b, reference='1', empty='0')
    (tmp_path / 'task').mkdir()
    (tmp_path / 'task' / 'approval.json').write_text('{}')

    assert check_command(monkeypatch, tmp_path) == 1

    first, approval = capsys.readouterr().out.splitlines()[:2]
    assert first == 'task: FAIL  reference 1.00, empty 0.00'
    assert approval.startswith('  approval: approval.json is invalid: ')


def test_a_task_without_a_solution_is_inconclusive_and_its_empty_answer_still_runs(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _rewards(e2b, reference='1', empty='0')

    assert check_command(monkeypatch, tmp_path, solution=False) == 2

    assert capsys.readouterr().out.splitlines()[:2] == [
        'task: INCONCLUSIVE  reference -, empty 0.00',
        '  reference_passes: the task has no solution/solve.sh to run',
    ]
    assert len(e2b.agents()) == len(e2b.graders()) == 1


@pytest.mark.parametrize('stage', ['script', 'sandbox start'])
def test_runs_without_a_verdict_are_inconclusive_and_their_logs_say_why(
    e2b: E2B,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stage: str,
) -> None:
    """E2B fails while the script runs, or before the run's sandbox starts."""

    def unreachable(*args: object, **kwargs: object) -> None:
        raise ConnectionError('E2B could not be reached')

    if stage == 'script':
        e2b.act = unreachable
    else:
        monkeypatch.setattr('deepgym.core.open_sandbox', unreachable)

    assert check_command(monkeypatch, tmp_path) == 2

    logs = check_logs(tmp_path)
    assert capsys.readouterr().out.splitlines()[0] == 'task: INCONCLUSIVE  reference -, empty -'
    assert (logs / 'reference-solve.log').read_text() == (
        'The run ended before the script left anything to grade: see the grade log.\n'
    )
    assert (logs / 'reference-grade.log').read_text() == (
        'No verdict (unknown_error): E2B could not be reached\n\n\n'
    )
    assert not e2b.graders()


def test_the_solve_log_says_when_the_agent_timeout_stopped_the_script(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run stopped at its timeout is still graded, as a run is."""
    _rewards(e2b, reference='1', empty='0')
    rewards = e2b.act

    def slow_reference(box: FakeSandbox, diff: bytes) -> None:
        rewards(box, diff)
        if diff:
            raise SandboxTimeoutError('command exceeded its timeout')

    e2b.act = slow_reference

    assert check_command(monkeypatch, tmp_path) == 0

    assert capsys.readouterr().out.startswith('task: PASS  reference 1.00, empty 0.00\n')
    solved = (check_logs(tmp_path) / 'reference-solve.log').read_text()
    assert solved == 'The script ended: stopped at the agent timeout\n\n\n'


def test_ctrl_c_deletes_what_the_check_started_and_names_it(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def interrupted(box: FakeSandbox, diff: bytes) -> None:
        raise KeyboardInterrupt

    e2b.act = interrupted

    assert check_command(monkeypatch, tmp_path) == 130

    err = capsys.readouterr().err
    (box,) = e2b.boxes
    (template,) = e2b.deleted_templates
    assert box.deleted and f'Deleted sandboxes: {box.id}' in err
    assert f'Deleted templates: {template}' in err and not Template.builds


@pytest.mark.parametrize(('reference', 'code'), [('1', 2), ('0', 1)])
def test_a_check_that_could_not_delete_what_it_started_is_no_pass(
    e2b: E2B,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    reference: str,
    code: int,
) -> None:
    """But if the task fails, that counts for more."""

    def refuse(name: str) -> None:
        raise sys.modules['e2b'].SandboxException('E2B is down')

    monkeypatch.setattr(sys.modules['e2b'].Sandbox, 'delete_snapshot', refuse)
    _rewards(e2b, reference=reference, empty='0')

    assert check_command(monkeypatch, tmp_path) == code

    out = capsys.readouterr().out.splitlines()
    (template,) = Template.builds
    assert out[0].endswith(f'  reference {reference}.00, empty 0.00')
    assert out[-1] == f'Not deleted (delete them in E2B): {template}'


def test_local_mode_only_loads_the_task_and_starts_nothing(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A Harbor task runs only in its image, and local mode has no sandbox to build it in."""

    def started(*args: object, **kwargs: object) -> FakeSandbox:
        raise AssertionError('a sandbox was started')

    monkeypatch.setattr('deepgym.core.open_sandbox', started)

    assert check_command(monkeypatch, tmp_path, '--mode', 'local') == 0

    out = capsys.readouterr().out.splitlines()
    assert out[0].endswith(
        'Harbor task (task.toml) loads; nothing ran: --mode e2b builds and grades it'
    )
    assert not e2b.boxes and not Template.builds and not check_logs(tmp_path).exists()
