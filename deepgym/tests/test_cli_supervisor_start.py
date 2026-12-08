"""How the CLI supervisor starts the CLI's transport, in either mode: its bridge's port, and what a
failure before the CLI starts, or a stop the supervisor makes itself, means for the run's
verdict."""

import base64
import functools
import re
import socketserver
import threading
import time
from pathlib import Path

import pytest

from deepgym import _cli_protect, _cli_worker, cli_runtime
from deepgym.exceptions import SandboxError, SandboxUnreachableError
from deepgym.models import Action
from deepgym.sandboxes import ExecResult, SandboxTimeoutError
from deepgym.session import SandboxBackend
from tests.test_cli_runtime import _eventually, _session, request
from tests.test_sandboxes import _USERS, FakeSandbox

_BRIDGE = 'Could not start the isolated provider proxy'
_PROTECT = 'Could not protect the CLI: claude is in no PATH folder only root owns'
_ENDINGS = {
    # The supervisor's own setup, on the policy's first action: nothing it did can be why (its
    # port is any free one, so there was none to take first).
    'own-setup-first-action': (_BRIDGE, False, False, False),
    # The same once the policy has acted: an earlier step can have filled the disk, say.
    'own-setup-after-a-step': (_BRIDGE, True, False, True),
    'protect-first-action': (_PROTECT, False, False, False),
    'protect-after-a-step': (_PROTECT, True, False, True),
    'disk-full': ('[Errno 28] No space left on device', False, False, True),
    'spawn-failed': ('[Errno 11] Resource temporarily unavailable', False, False, True),
    'after-the-cli-started': (_BRIDGE, False, True, True),
}


@pytest.mark.parametrize(('error', 'acted', 'started', 'verdict'), _ENDINGS.values(), ids=_ENDINGS)
def test_a_supervision_failure_has_no_verdict_only_when_nothing_the_policy_did_can_be_why(
    monkeypatch, error, acted, started, verdict
) -> None:
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    status = {'exit_code': -1, 'stop_reason': None, 'error': error}
    gone = {'data': '', 'status': status, 'alive': False, 'started': started}
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: gone)
    monkeypatch.setattr(backend, 'verify', lambda *args, **kwargs: pytest.fail('graded'))
    session = _session(backend)
    if acted:
        session.step(Action(action_type='bash', content='true'))
    with pytest.raises(SandboxError, match=re.escape(error)) as raised:
        session.run_cli(request(timeout=None), lambda event: None)
    assert isinstance(raised.value, SandboxUnreachableError) is not verdict
    assert session.score().has_verdict is verdict


_LATE = {  # a version error beside a stop, after a step or not, the CLI started or not: scored?
    'first-action': (None, False, False, False),
    'after-a-step': (None, True, False, True),
    'beside-output-limit-once-started': ('output_limit', False, True, True),
    'the-deadline-stopped-the-check-after-a-step': ('time_budget', True, False, False),
}


@pytest.mark.parametrize(('stop', 'acted', 'started', 'scored'), _LATE.values(), ids=_LATE)
def test_a_version_error_holds_only_on_the_first_action(
    monkeypatch, stop, acted, started, scored
) -> None:
    # The supervisor checks the CLI, fixed at setup, before it starts it: once the agent acted,
    # the agent may be why the check failed, so the run is scored, even for a wrong image. The
    # poll tries the lock before it reads the status, so a real one can come with alive set.
    status = {'exit_code': -1, 'stop_reason': stop, 'version_error': 'old'}
    ended = {'data': '', 'status': status, 'alive': True, 'started': started}
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: ended)
    session = _session(SandboxBackend(FakeSandbox(False, [_USERS])))
    if acted:
        session.step(Action(action_type='bash', content='true'))
    run = functools.partial(session.run_cli, request(timeout=None), lambda event: None)
    if scored:
        with pytest.raises(cli_runtime.CliExecutionError, match='CLI supervision failed: old'):
            run()
    else:  # the agent ends its run as setup_error, no verdict, or beside time_budget as that
        assert run().version_error == 'old'


@pytest.mark.parametrize('acted', [False, True], ids=['first-action', 'after-a-step'])
def test_a_supervisor_that_dies_before_the_cli_has_no_verdict_only_on_the_first_action(
    monkeypatch, acted
) -> None:
    gone = {'data': '', 'status': None, 'alive': False, 'started': False}
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: gone)
    session = _session(SandboxBackend(FakeSandbox(False, [_USERS])))
    if acted:  # an earlier step can have filled the disk, say
        session.step(Action(action_type='bash', content='true'))
    with pytest.raises(SandboxError, match='died before it started the CLI') as raised:
        session.run_cli(request(timeout=None), lambda event: None)
    assert isinstance(raised.value, SandboxUnreachableError) is not acted


def _fails(command: str, timeout: int) -> ExecResult:  # no process left to fork, say
    return ExecResult(1, 'BlockingIOError: [Errno 11] Resource temporarily unavailable')


def _stalls(command: str, timeout: int) -> ExecResult:  # a sandbox too slow to answer in time
    raise SandboxTimeoutError(f'command exceeded {timeout}s')


@pytest.mark.parametrize(
    ('launcher', 'printed'),
    [(_fails, 'BlockingIOError'), (_stalls, 'command exceeded 30s')],
    ids=['fails', 'times-out'],
)
@pytest.mark.parametrize('acted', [False, True], ids=['first-action', 'after-a-step'])
def test_a_supervisor_that_does_not_start_has_no_verdict_only_on_the_first_action(
    monkeypatch: pytest.MonkeyPatch, acted: bool, launcher, printed: str
) -> None:
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    launch = backend.exec_trusted

    def execute(command: str, timeout: int) -> ExecResult:
        return (launcher if ' supervise ' in command else launch)(command, timeout)

    monkeypatch.setattr(backend, 'exec_trusted', execute)
    gone = {'data': '', 'status': None, 'alive': False, 'started': False}
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: gone)
    monkeypatch.setattr(backend, 'verify', lambda *args, **kwargs: pytest.fail('graded'))
    session = _session(backend)
    if acted:  # an earlier step can have used up the processes or the disk
        session.step(Action(action_type='bash', content='true'))
    with pytest.raises(SandboxError, match=f'did not start: {printed}') as raised:
        session.run_cli(request(timeout=None), lambda event: None)
    # No CLI ran: on the first action nothing the policy did can be why.
    assert isinstance(raised.value, SandboxUnreachableError) is not acted
    result = session.score()
    assert result.has_verdict is acted
    assert result.error_type == ('policy_sandbox_failure' if acted else 'sandbox_error')
    assert printed in result.stderr + result.output


_UNSTARTED = {  # a last poll that says the CLI never started, after the host read its output
    'version-error': {'exit_code': -1, 'stop_reason': None, 'version_error': 'old'},
    'effort-error': {'exit_code': -1, 'stop_reason': None, 'version_error': 'Cannot resolve x'},
    'setup-failure': {'exit_code': -1, 'stop_reason': None, 'error': _BRIDGE},
    'supervisor-gone': None,
}


@pytest.mark.parametrize('started', [True, False], ids=['said-started', 'output-only'])
@pytest.mark.parametrize('says', _UNSTARTED.values(), ids=_UNSTARTED)
def test_what_the_host_read_of_the_cli_shows_it_started(
    monkeypatch: pytest.MonkeyPatch, says: dict | None, started: bool
) -> None:
    # The sandbox says whether the output file exists, and its agent can remove it: the bytes
    # the host already read cannot be taken back, so the run is scored, on the first action too,
    # whether or not the poll that brought them said the CLI had started.
    printed = base64.b64encode(b'{"type": "assistant"}\n').decode()
    packets = iter([{'data': printed, 'status': None, 'alive': True, 'started': started}])
    later = {'data': '', 'status': says, 'alive': False, 'started': False}  # cleanup's polls too
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: next(packets, later))
    monkeypatch.setattr(cli_runtime.time, 'sleep', lambda seconds: None)
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    with pytest.raises(SandboxError) as raised:
        backend.run_cli(request(timeout=None, first_action=True), lambda event: None)
    assert not isinstance(raised.value, SandboxUnreachableError)


_AWAKE, _FORGED = 'the host was not asleep', 'its status is malformed'
_ASLEEP = {  # seconds the host sleeps at each pause between polls (its wall clock runs on, its
    # monotonic clock stops), seconds each poll and its read of the output take (both clocks
    # run), the stop the host asked for, the run's deadline, and how the run fails (None: the
    # supervisor's provider_error holds, with no verdict)
    'asleep-between-polls': ([130], 0, 0, None, None, None),
    'asleep-two-polls-before-the-status': ([130, 0, 0], 0, 0, None, None, None),  # being written
    'asleep-then-awake-20-s-before-it': ([130, 0, 0], 10, 0, None, None, None),
    'asleep-then-awake-40-s-before-it': ([130, 0, 0, 0, 0], 10, 0, None, None, _AWAKE),
    'asleep-twice': ([118, 0, 0, 0, 130], 10, 0, None, None, None),
    'asleep-within-the-slack': ([118], 0, 0, None, None, None),
    'asleep-too-briefly': ([100], 0, 0, None, None, _AWAKE),
    'asleep-but-the-wall-clock-went-back': ([-170], 0, 0, None, None, _AWAKE),
    'asleep-on-a-run-with-a-deadline': ([130], 0, 0, None, 3600, _FORGED),
    'polls-on-time': ([0], 0, 0, None, None, _AWAKE),  # written in the sandbox
    'slow-poll': ([0], 130, 0, None, None, _AWAKE),  # a big output, a starved sandbox, a stall
    'slow-read-of-the-output': ([0], 0, 130, None, None, _AWAKE),
    'asked-for-by-the-host': ([0], 0, 0, 'provider_error', None, None),  # and written back
    'model-mismatch-asked-for': ([0], 0, 0, 'model_mismatch', None, None),
    'setup-error-asked-for': ([0], 0, 0, 'setup_error', None, None),
}


@pytest.mark.parametrize(
    ('pauses', 'polling', 'reading', 'asked', 'deadline', 'failure'), _ASLEEP.values(), ids=_ASLEEP
)
def test_a_host_gone_stop_holds_only_if_the_host_slept(
    monkeypatch, pauses, polling, reading, asked, deadline, failure
) -> None:
    wall, mono, shift, sleeps = time.time, time.monotonic, [0.0, 0.0], iter(pauses)

    def move(seconds: float, *, asleep: bool = False) -> None:
        shift[0] += seconds
        shift[1] += 0 if asleep else seconds

    monkeypatch.setattr(cli_runtime.time, 'time', lambda: wall() + shift[0])
    monkeypatch.setattr(cli_runtime.time, 'monotonic', lambda: mono() + shift[1])
    monkeypatch.setattr(cli_runtime.time, 'sleep', lambda seconds: move(next(sleeps), asleep=True))
    running = {'data': '', 'status': None, 'alive': True, 'started': True}
    printed = {**running, 'data': base64.b64encode(b'{"type": "assistant"}\n').decode()}
    stop = asked or 'provider_error'  # as the supervisor writes it
    ended = {**running, 'status': {'exit_code': -9, 'stop_reason': stop}}
    packets = iter([printed, *[running] * (len(pauses) - 1), ended])

    def poll(*args: object) -> dict:
        move(polling)
        return next(packets)

    def read(event: dict) -> str | None:  # the host reading the CLI's output
        move(reading)
        return asked

    monkeypatch.setattr(cli_runtime, '_poll', poll)
    run = functools.partial(
        SandboxBackend(FakeSandbox(False, [_USERS])).run_cli, request(timeout=deadline), read
    )
    if failure is None:  # the agent ends its run with that stop, with no verdict
        assert run().stop_reason == stop
    else:
        with pytest.raises(cli_runtime.CliExecutionError, match=failure):
            run()


_RAISED = {  # how each module the supervisor runs raises its own setup failures
    'bridge': (_cli_worker, f"RuntimeError('{_BRIDGE}')"),
    'protect': (_cli_protect, "RuntimeError(f'Could not protect the CLI: {exc}')"),
}


@pytest.mark.parametrize(('source', 'raised'), _RAISED.values(), ids=_RAISED)
def test_the_supervisor_reports_its_setup_failures_as_its_own(source, raised: str) -> None:
    # What the supervisor writes is what the host looks for: tests/test_cli_relay_supervisor.py
    # and tests/test_cli_protect_linux.py run it to those failures.
    assert raised in Path(source.__file__).read_text()
    assert raised.split("'")[1].startswith(cli_runtime._SETUP_FAILURES)


def test_two_runs_bridges_listen_side_by_side_on_free_ports(monkeypatch, tmp_path) -> None:
    # The system picks the port: no process can hold it first, and runs never collide.
    release = threading.Event()
    monkeypatch.setattr(socketserver.BaseServer, 'serve_forever', lambda self, *a: release.wait(30))
    folders = [tmp_path / 'one', tmp_path / 'two']
    bridges = []
    for folder in folders:
        folder.mkdir()
        bridges.append(threading.Thread(target=_cli_worker._bridge, args=(folder,), daemon=True))
        bridges[-1].start()
    try:
        assert _eventually(lambda: all((folder / 'port').exists() for folder in folders))
        assert len({(folder / 'port').read_text() for folder in folders}) == 2
    finally:
        release.set()
        for bridge in bridges:
            bridge.join(30)


def test_the_port_file_holds_the_whole_port_when_it_appears(monkeypatch, tmp_path) -> None:
    def slowly(path: Path, text: str, *args: object, **kwargs: object) -> int:
        with open(path, 'w') as file:  # there, empty, a moment before its text
            file.flush()
            time.sleep(0.3)
            return file.write(text)

    monkeypatch.setattr(Path, 'write_text', slowly)
    monkeypatch.setattr(socketserver.BaseServer, 'serve_forever', lambda self, *args: None)
    seen = []

    def watch() -> None:
        while not (tmp_path / 'port').exists():
            time.sleep(0.001)
        seen.append((tmp_path / 'port').read_text())

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    _cli_worker._bridge(tmp_path)
    watcher.join(10)
    assert seen and seen[0].isdecimal()
