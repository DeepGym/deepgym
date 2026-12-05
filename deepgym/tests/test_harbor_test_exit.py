"""How a Harbor task's tests/test.sh ending is graded: once it started on the agent's
submission, whatever stops it or its reward is the agent's 0; before, it has no verdict."""

import stat
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.exceptions import SandboxDiedError
from deepgym.harbor import HarborEnvironment, HarborTask
from deepgym.harbor.grading import REWARD_DIR, can_start
from deepgym.models import RunResult
from deepgym.sandboxes import ExecResult, SandboxTimeoutError
from tests.test_harbor import HELLO
from tests.test_harbor_isolation import _CHECK_START, _ENCODED, _box, _index
from tests.test_sandboxes import FakeSandbox

_RUN_TESTS = '/bin/bash -c /tests/test.sh'
_RESTORE = 'tar -xzpf'
_READ_REWARD = 'for name in reward.json'
_CLEAR_REWARDS = f'rm -rf {REWARD_DIR}'
_OFFLINE = '/usr/bin/nsenter --net='


def _task(first_line: str) -> HarborTask:
    """The hello task with *first_line* at the top of its tests/test.sh."""
    task = HarborTask.from_dir(HELLO)
    script = first_line.encode() + b'\n' + task.tests['test.sh']
    return task.model_copy(update={'tests': {**task.tests, 'test.sh': script}})


def _graded(
    dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    reward: str,
    answer: Callable[[str], ExecResult | None],
    task: HarborTask | None = None,
    *,
    blocked: bool = True,
) -> tuple[RunResult, FakeSandbox]:
    """One Harbor run of *task* (the hello task by default) whose grader prints *reward* as
    its listing and answers a command *answer* returns a result for; and the grader, which
    records the commands it answered itself. A grader whose provider doesn't block the
    network (*blocked* False) runs an offline task's tests in DeepGym's offline namespace."""
    agent, grader = _box(_ENCODED), _box((_READ_REWARD, reward), blocked=blocked)
    boxes = iter((agent, grader))
    monkeypatch.setattr(dg, 'open_sandbox', lambda env: next(boxes))
    grader_exec = grader.exec

    def run(command: str, **kwargs: object) -> ExecResult:
        return answer(command) or grader_exec(command, **kwargs)

    monkeypatch.setattr(grader, 'exec', run)
    environment = HarborEnvironment.from_task(task or HarborTask.from_dir(HELLO))
    result = dg.run_batch(environment, ['echo ok > answer.txt']).results[0]
    assert agent.deleted and grader.deleted
    return result, grader


def _judged_zero(result: RunResult) -> bool:
    return (result.has_verdict, result.score, result.error_type) == (
        True,
        0.0,
        'policy_sandbox_failure',
    )


@pytest.mark.parametrize(
    'reward', ['reward.txt\n0\n', 'reward.txt\n1\n', 'none'], ids=['failed', 'passed', 'none']
)
@pytest.mark.parametrize('code', [3, 4, 5])
def test_an_abnormal_end_of_the_tests_is_the_agents_zero(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, code: int, reward: str
) -> None:
    """pytest exits 3 to 5 on an internal error, a usage error or no tests collected, and
    the agent's code can cause each: with no verdict, a failing agent would dodge its 0."""

    def tests_end(command: str) -> ExecResult | None:
        return ExecResult(code, 'tests ended') if _RUN_TESTS in command else None

    result, _ = _graded(local_dg, monkeypatch, reward, tests_end)

    assert _judged_zero(result) and not result.passed
    assert result.metrics and result.metrics['tests_exit_code'] == code


@pytest.mark.parametrize('when', [_RUN_TESTS, _READ_REWARD], ids=['tests', 'reward_read'])
def test_a_sandbox_that_dies_once_the_tests_started_is_the_agents_zero(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    """The tests run the agent's code as root, which can kill the sandbox (kill -9 1)."""

    def dies(command: str) -> ExecResult | None:
        if when in command:
            raise SandboxDiedError('the sandbox stopped')
        return None

    result, _ = _graded(local_dg, monkeypatch, 'reward.txt\n1\n', dies)

    assert _judged_zero(result) and 'the sandbox stopped' in result.output


@pytest.mark.parametrize('when', [_CLEAR_REWARDS, _CHECK_START], ids=['clearing', 'start_check'])
def test_a_sandbox_that_dies_before_the_tests_start_has_no_verdict(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    def dies(command: str) -> ExecResult | None:
        if _RUN_TESTS in command:
            pytest.fail('the tests ran after the sandbox died')
        if when in command:
            raise SandboxDiedError('the sandbox stopped')
        return None

    result, _ = _graded(local_dg, monkeypatch, 'reward.txt\n1\n', dies)

    assert (result.has_verdict, result.error_type) == (False, 'sandbox_error')


@pytest.mark.parametrize(
    'failure',
    [SandboxTimeoutError('read timed out'), ExecResult(1, 'cat: read error')],
    ids=['timeout', 'failed'],
)
def test_a_reward_that_can_not_be_read_is_the_agents_zero(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, failure: Exception | ExecResult
) -> None:
    """The tests can leave a reward the read stalls on (a huge file) or fails on."""

    def unreadable(command: str) -> ExecResult | None:
        if _READ_REWARD not in command:
            return None
        if isinstance(failure, Exception):
            raise failure
        return failure

    result, grader = _graded(local_dg, monkeypatch, 'reward.txt\n1\n', unreadable)

    assert _judged_zero(result) and 'could not be read' in result.output
    # Only what the tests write counts: the reward folder is emptied just before them.
    assert _index(grader, _CLEAR_REWARDS) < _index(grader, _RUN_TESTS)


def test_a_broken_task_whose_tests_can_not_start_has_no_verdict(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its "#!" program is missing on the clean grader, before the submission is there:
    the task's own failure. Nothing of the agent's is restored, and nothing runs."""
    task = _task('#!/opt/missing/python')

    def missing(command: str) -> ExecResult | None:
        if _RUN_TESTS in command or _RESTORE in command:
            pytest.fail('the submission was restored or the tests ran')
        return ExecResult(1, '') if _CHECK_START in command else None

    result, _ = _graded(local_dg, monkeypatch, 'reward.txt\n0\n', missing, task)

    assert (result.has_verdict, result.error_type) == (False, 'verifier_error')
    assert 'can not start' in result.output


def test_a_broken_offline_namespace_makes_a_broken_task(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hello task's tests have no network, so they run in the offline namespace, and
    so does the start check. A namespace that fails on the clean grader fails every
    attempt the same way, the reference included: the task is broken, no verdict."""

    def broken(command: str) -> ExecResult | None:
        if _RUN_TESTS in command or _RESTORE in command:
            pytest.fail('the submission was restored or the tests ran')
        return _namespace_fails(command)

    result, _ = _graded(local_dg, monkeypatch, 'reward.txt\n1\n', broken, blocked=False)

    assert (result.has_verdict, result.error_type) == (False, 'verifier_error')
    assert 'reassociate to namespace failed' in result.output


def test_a_broken_offline_namespace_leaves_a_task_with_network_alone(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests that have network run outside the offline namespace, and so does their start
    check: a namespace that fails there changes nothing, and the run is graded."""
    public = HarborTask.from_dir(HELLO).model_copy(update={'verifier_network': 'public'})

    result, _ = _graded(
        local_dg, monkeypatch, 'reward.txt\n1\n', _namespace_fails, public, blocked=False
    )

    assert (result.has_verdict, result.score) == (True, 1.0)


def _namespace_fails(command: str) -> ExecResult | None:
    """Fail every command run in the offline namespace, as a namespace that broke would."""
    if command.startswith(_OFFLINE):
        return ExecResult(1, 'nsenter: reassociate to namespace failed')
    return None


@pytest.mark.parametrize(
    'first_line',
    ['#!/usr/bin/env /app/.venv/bin/python', '#!/app/.venv/bin/python'],
    ids=['through_env', 'direct'],
)
def test_a_program_the_agents_files_took_away_is_its_zero(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, first_line: str
) -> None:
    """The program is in the work directory on the clean grader, so the tests can start;
    the agent's submission replaced the work directory without it, so they can't. The
    check ran before the submission was there, so that failure is the agent's 0."""

    def removed(command: str) -> ExecResult | None:
        return ExecResult(127, 'No such file or directory') if _RUN_TESTS in command else None

    result, grader = _graded(local_dg, monkeypatch, 'none', removed, _task(first_line))

    assert _judged_zero(result) and result.metrics['tests_exit_code'] == 127
    checked = _index(grader, _CHECK_START)
    assert first_line in grader.commands[checked]
    assert checked < _index(grader, _RESTORE)


def test_a_program_only_on_the_work_directorys_path_makes_a_broken_task(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The image's PATH has a work-directory folder holding the program `env` runs; the
    tests never get that folder on their PATH. The start check runs with the tests' own
    variables, so it misses the program as test.sh would, for every attempt: the task is
    broken, no verdict, never a 0 for all, the reference included."""
    venv = tmp_path / 'venv-bin'  # where the image has it: in the work directory
    venv.mkdir()
    (venv / 'deepgym-fakepy').write_text('#!/bin/sh\nexit 0\n')
    (venv / 'deepgym-fakepy').chmod(stat.S_IRWXU)

    def grader(command: str) -> ExecResult | None:
        if _RUN_TESTS in command or _RESTORE in command:
            pytest.fail('the submission was restored or the tests ran')
        if '"${PATH-}"' in command:  # the image's variables
            return ExecResult(0, f'{venv}:/usr/bin:/bin\0\0\0\0')
        if 'realpath -ez' in command:  # where its PATH entries lead
            return ExecResult(0, '/app/.venv/bin\0/usr/bin\0/bin\0')
        if _CHECK_START in command:  # run the check itself, as the grader would
            assert str(venv) not in command
            return ExecResult(subprocess.run(['/bin/sh', '-c', command]).returncode, '')
        return None

    task = _task('#!/usr/bin/env deepgym-fakepy')
    result, _ = _graded(local_dg, monkeypatch, 'none', grader, task)

    assert (result.has_verdict, result.error_type) == (False, 'verifier_error')


def _checks(first_line: bytes) -> bool:
    """Whether the start check passes for a test.sh whose first line is *first_line*."""
    return subprocess.run(['bash', '-c', can_start(first_line.decode())]).returncode == 0


@pytest.mark.parametrize(
    ('first_line', 'starts'),
    [
        (b'exit 0', True),
        (b'#!/bin/bash', True),
        (b'#! /bin/bash', True),
        (b'#!/usr/bin/env bash', True),
        (b'#!/usr/bin/env /bin/bash', True),
        (b'#!/bin/bash\r', False),
        (b'#!/nonexistent/sh', False),
        (b'#!/usr/bin/env nosuchprogram-xyz', False),
        (b'#!/usr/bin/env /nonexistent/python', False),
    ],
)
def test_the_start_check_agrees_with_bash(tmp_path: Path, first_line: bytes, starts: bool) -> None:
    script = tmp_path / 'test.sh'
    script.write_bytes(first_line + b'\nexit 0\n')
    script.chmod(stat.S_IRWXU)

    run = subprocess.run(['bash', '-c', str(script)], capture_output=True)

    assert (_checks(first_line), run.returncode not in (126, 127)) == (starts, starts)
