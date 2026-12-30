"""A function env's final verifier in a session: a disk the agent filled, processes it left."""

from __future__ import annotations

import errno
import os
import shlex
import subprocess
import time
from pathlib import Path

import pytest

import deepgym.session as session_module
from deepgym import DeepGym, solution_runtime
from deepgym.exceptions import SandboxDiedError, SandboxUnreachableError
from deepgym.models import Action, Environment, MultiTurnEnvironment, RunResult
from deepgym.sandboxes import ExecResult, SandboxTimeoutError
from deepgym.session import SandboxBackend, Session, VerifierOutput
from deepgym.session_env import SOLUTION_FILE, as_session_env
from tests.test_sandboxes import _USERS, FakeSandbox

PASS = VerifierOutput(0, '{"score": 1.0, "passed": true}', '')
# What the crash guard prints for a verifier that ran out of time before it read the
# answer: no verdict. A process the agent left hogging the sandbox makes it.
HUNG = VerifierOutput(
    2, '{"score": 0.0, "passed": false, "details": "starved", "error_type": "timeout"}', ''
)
SURVIVOR = ExecResult(1, 'agent processes still running: 41')
BASH = Action(action_type='bash', content='sleep 1000 &')

# How stopping the agent's processes can fail once it acted, and whether the episode keeps
# a verdict: only the provider or the network failing is ours.
STOP_FAILURES = {
    'a-process-survived': (SURVIVOR, True),
    'timed-out': (SandboxTimeoutError('Command exceeded 30s timeout'), True),
    'sandbox-died': (SandboxDiedError('the sandbox stopped'), True),
    'provider-unreachable': (SandboxUnreachableError('sandbox provider unreachable'), False),
}


def _graded(session: Session, actions: list[Action]) -> RunResult:
    """Start *session*, take *actions*, and score it."""
    with session:
        session.start()
        for action in actions:
            session.step(action)
        return session.score()


def _stand_in(
    monkeypatch: pytest.MonkeyPatch, stop: Exception | ExecResult | None = None
) -> tuple[SandboxBackend, list[str]]:
    """A backend on a stand-in E2B sandbox (egress blocked, so no agent PID namespace). The
    agent left a hog that starves the verifier until it is killed; *stop* is how killing it
    fails. The list logs, in order, the stop's command and ``verify``."""
    backend = SandboxBackend(FakeSandbox(True, [_USERS]))
    answered = backend.exec_trusted
    log: list[str] = []

    def execute(command: str, timeout: int) -> ExecResult:
        if 'kill -9 -1' not in command:
            return answered(command, timeout)
        assert timeout > 600  # a killed process can wait for a slow disk
        log.append(command)
        if isinstance(stop, Exception):
            raise stop
        return stop or ExecResult(0, '')

    def verify(code: str, timeout: int, env: dict[str, str] | None = None) -> VerifierOutput:
        log.append('verify')
        return PASS if len(log) > 1 else HUNG

    monkeypatch.setattr(backend, 'exec_trusted', execute)
    monkeypatch.setattr(backend, 'verify', verify)
    return backend, log


def _function_env() -> MultiTurnEnvironment:
    return as_session_env(Environment(task='t', verifier_code='return True\n'))


def test_a_leftover_hog_is_killed_before_the_verifier(monkeypatch: pytest.MonkeyPatch) -> None:
    backend, log = _stand_in(monkeypatch)

    result = _graded(Session(_function_env(), backend), [BASH])

    assert (result.has_verdict, result.passed) == (True, True)
    stop, graded = log
    assert graded == 'verify'
    # As the agent's user (997 in _USERS), then the check for survivors of that uid, given
    # time to go, then the release of what it left in shared memory.
    assert '--reuid=997' in stop.split("sh -c 'kill -9 -1'")[0]
    release = session_module._standalone('_shared_memory.py', '997')
    assert stop.endswith(f'verify_empty 997 600 && {release}')


@pytest.mark.parametrize('stopped', [True, False], ids=['stopped', 'may-grade-a-service'])
def test_the_agents_tasks_are_capped_where_it_is_stopped(stopped: bool) -> None:
    box = FakeSandbox(True, [_USERS])
    service = MultiTurnEnvironment(task='t', final_verifier_code='print(1)')
    with Session(_function_env() if stopped else service, SandboxBackend(box)) as session:
        session.start()
        session.step(Action(action_type='bash', content='ulimit -Hu'))

    words = shlex.split(next(command for command in box.commands if 'ulimit -Hu' in command))
    script = words[words.index('bash') + 2]  # bash -c SCRIPT
    if not stopped:
        assert script == 'ulimit -Hu'
        return
    # Run here: the agent's own shell lowers the limit, so nothing it starts can raise it.
    limit = subprocess.run(['bash', '-c', script], capture_output=True, text=True, check=True)
    assert limit.stdout.strip() == str(session_module.AGENT_TASKS)
    # A limit it can't set (it can't raise one already lower) runs nothing.
    lower = f'ulimit -Su 100; ulimit -Hu 100; {script}'
    refused = subprocess.run(['bash', '-c', lower], capture_output=True, text=True)
    assert (refused.returncode, refused.stdout) == (125, '')


def test_an_env_that_may_grade_a_service_keeps_it(monkeypatch: pytest.MonkeyPatch) -> None:
    backend, log = _stand_in(monkeypatch)
    env = MultiTurnEnvironment(task='t', final_verifier_code='print(1)')

    _graded(Session(env, backend), [BASH])

    assert log == ['verify']


@pytest.mark.parametrize(('stop', 'verdict'), STOP_FAILURES.values(), ids=STOP_FAILURES)
def test_a_stop_that_fails_after_acting(
    monkeypatch: pytest.MonkeyPatch, stop: Exception | ExecResult, verdict: bool
) -> None:
    backend, log = _stand_in(monkeypatch, stop)

    result = _graded(Session(_function_env(), backend), [BASH])

    assert 'verify' not in log  # a process may still run, so the verifier never looks
    assert result.has_verdict is verdict
    assert result.score == 0.0 and not result.passed
    assert result.error_type == ('policy_sandbox_failure' if verdict else 'sandbox_error')


def test_a_stop_that_fails_before_acting_has_no_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    backend, log = _stand_in(monkeypatch, SURVIVOR)

    result = _graded(Session(_function_env(), backend), [])

    assert 'verify' not in log
    assert (result.has_verdict, result.error_type) == (False, 'sandbox_error')


def test_the_local_backend_kills_what_the_agent_left(
    local_dg: DeepGym, sorting_env: Environment
) -> None:
    leftover = Action(action_type='bash', content='sleep 60 >/dev/null 2>&1 & echo $!')
    with local_dg.session(as_session_env(sorting_env)) as session:
        session.start()
        pid = session.step(leftover).observation.content.strip()
        assert _running(pid)
        assert session.score().has_verdict
        deadline = time.monotonic() + 5
        while _running(pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _running(pid)


def _running(pid: str) -> bool:
    """Whether process *pid* still runs (a zombie doesn't)."""
    state = subprocess.run(['ps', '-o', 'stat=', '-p', pid], capture_output=True, text=True)
    return state.stdout.strip()[:1] not in ('', 'Z')


def _runtime_with(monkeypatch: pytest.MonkeyPatch, old: str, new: str) -> None:
    """Ship sessions a deepgym_solution with *old* replaced by *new*: a stand-in machine."""
    assert session_module.RUNTIME_SOURCE.count(old) == 1
    monkeypatch.setattr(
        session_module, 'RUNTIME_SOURCE', session_module.RUNTIME_SOURCE.replace(old, new)
    )


@pytest.mark.parametrize(
    ('acted', 'error_type', 'verdict'),
    [(True, 'policy_sandbox_failure', True), (False, 'sandbox_full', False)],
)
def test_a_full_disk_is_the_agents_once_it_acted(
    monkeypatch: pytest.MonkeyPatch,
    local_dg: DeepGym,
    sorting_env: Environment,
    acted: bool,
    error_type: str,
    verdict: bool,
) -> None:
    _runtime_with(monkeypatch, 'free_bytes = disk.f_bavail * disk.f_frsize', 'free_bytes = 0')
    write = Action(action_type='write_file', path=SOLUTION_FILE, content='def sort_list(l): ...')
    actions = [write, Action(action_type='done')] if acted else []

    result = _graded(local_dg.session(as_session_env(sorting_env)), actions)

    assert (result.has_verdict, result.error_type, result.score) == (verdict, error_type, 0.0)


def test_any_other_launch_failure_stays_the_machines(
    monkeypatch: pytest.MonkeyPatch, local_dg: DeepGym, sorting_env: Environment
) -> None:
    _runtime_with(monkeypatch, '    if probe.returncode != 0:\n', '    if True:\n')
    write = Action(action_type='write_file', path=SOLUTION_FILE, content='def sort_list(l): ...')

    result = _graded(local_dg.session(as_session_env(sorting_env)), [write])

    assert (result.has_verdict, result.error_type) == (False, 'sandbox_error')


@pytest.mark.parametrize(
    ('code', 'consulted', 'raised'),
    [
        (errno.ENOSPC, False, solution_runtime.SandboxFullError),
        (errno.EACCES, False, solution_runtime.LaunchError),
        (errno.ENOSPC, True, solution_runtime.SolutionError),  # the solution may have filled it
    ],
)
def test_a_full_disk_while_launching(
    monkeypatch: pytest.MonkeyPatch, code: int, consulted: bool, raised: type
) -> None:
    def failing(**_: object) -> str:
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(solution_runtime.tempfile, 'mkdtemp', failing)
    monkeypatch.setattr(solution_runtime, '_consulted', consulted)

    with pytest.raises(BaseException) as caught:  # LaunchError isn't an Exception
        with solution_runtime._launching():
            solution_runtime._preflight()
    assert type(caught.value) is raised


def test_a_root_agent_is_refused_before_any_kill() -> None:
    box = FakeSandbox(True, [_USERS])
    backend = SandboxBackend(box, vm_user='root')  # a Harbor image account

    result = _graded(Session(_function_env(), backend), [BASH])

    assert (result.has_verdict, result.error_type) == (False, 'verifier_error')
    assert 'runs as root' in result.output
    assert not [command for command in box.commands if 'kill -9 -1' in command]


def test_the_stop_runs_the_namespace_check() -> None:
    verify = session_module._standalone('_pid_namespace.py', 'verify_empty', '0', '5')

    refused = subprocess.run(['sh', '-c', verify], capture_output=True, text=True)

    assert refused.returncode == 1
    assert 'Refusing to inspect root' in refused.stderr


@pytest.mark.skipif(not Path('/proc/self/status').exists(), reason='needs Linux /proc')
def test_the_stop_reads_proc() -> None:
    def check(uid: int) -> subprocess.CompletedProcess:
        verify = session_module._standalone('_pid_namespace.py', 'verify_empty', str(uid), '0')
        return subprocess.run(['sh', '-c', verify], capture_output=True, text=True)

    assert check(4_000_000).returncode == 0  # no process runs as this uid
    mine = check(os.getuid())  # this test's own process does
    assert mine.returncode == 1
    assert 'survived its stop' in mine.stderr
