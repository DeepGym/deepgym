"""How a Harbor task's tests/test.sh ending is graded: once it started on the agent's
submission, whatever stops it or its reward is the agent's 0; before, it has no verdict."""

from collections.abc import Callable

import pytest

from deepgym import DeepGym
from deepgym.exceptions import SandboxDiedError
from deepgym.harbor import HarborEnvironment, HarborTask
from deepgym.harbor.grading import REWARD_DIR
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
    assert 'can not start' in result.output and 'program is missing' in result.output


def test_a_start_check_out_of_time_is_no_error_of_the_verifiers_own(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slow grader can take over a minute to start a program as well."""

    def slow(command: str) -> ExecResult | None:
        if _CHECK_START in command:
            raise SandboxTimeoutError('command exceeded 60s')
        return None

    result, _ = _graded(local_dg, monkeypatch, 'reward.txt\n1\n', slow, _task('#!/bin/sh'))

    assert (result.has_verdict, result.error_type) == (False, 'timeout')
    assert 'did not end within 60 s' in result.output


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
    assert _index(grader, _CHECK_START) < _index(grader, _RESTORE)
