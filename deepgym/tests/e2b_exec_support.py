"""A stand-in E2B SDK that runs each command's script in this machine's bash and answers for
its process as E2B's daemon does. The process runs on when its stream ends, and what it
prints with no client listening is lost. It ends once its script and every holder of its
output pipes are done, or once the daemon kills the script's bash alone at the stream's
deadline, and E2B holds its exit code (-1 if a signal ended the script) until the test makes
E2B forget it."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import threading
import time
import types
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from tests.test_sandboxes import _install, e2b_missing, e2b_sandbox_module

BAD_GATEWAY = '502 Server Error: Bad Gateway. Please try again in 30 seconds.'
OUTPUT = 'deepgym.sandboxes.e2b.exec_output'
RECOVERY = 'deepgym.sandboxes.e2b.exec_record'
STREAM = 'deepgym.sandboxes.e2b.exec_stream'


class SlowError(Exception):
    """E2B's TimeoutException."""


class UnreachableError(SlowError):
    """E2B's SandboxUnreachableException, which its front end's 502 page becomes."""


class StoppedError(SlowError):
    """E2B's SandboxNotRunningException."""


class ConnectError(Exception):
    """connectrpc's error, which the SDK raises with the connection's error as its cause."""


class ExitError(Exception):
    """E2B's CommandExitException."""

    def __init__(self, stdout: str, stderr: str, exit_code: int) -> None:
        super().__init__(exit_code)
        self.stdout, self.stderr, self.exit_code = stdout, stderr, exit_code


def connect_error(cause: OSError) -> ConnectError:
    """The SDK's error for a request that failed for *cause*."""
    error = ConnectError(str(cause))
    error.__cause__ = cause
    return error


def dropped() -> ConnectError:
    """The error of a stream a proxy ended."""
    return connect_error(ConnectionResetError('peer closed connection without TLS close_notify'))


class Process:
    """A command's script, run as E2B's daemon runs it."""

    def __init__(self, script: str) -> None:
        self.args = ['-l', '-c', script]  # E2B's login shell's arguments
        self._bash = subprocess.Popen(
            ['/bin/bash', '-c', script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        self.pid = self._bash.pid
        self._printed = (bytearray(), bytearray())
        pipes = (self._bash.stdout, self._bash.stderr)
        self._readers = [
            threading.Thread(target=lambda pipe=pipe, into=into: into.extend(pipe.read()))
            for pipe, into in zip(pipes, self._printed)
        ]
        for reader in self._readers:
            reader.start()

    killed_at_deadline = False

    def ended(self) -> bool:
        done = self._bash.poll() is not None and not any(r.is_alive() for r in self._readers)
        return done or self.killed_at_deadline

    def wait(self, seconds: float) -> bool:
        """Wait up to *seconds* for the process to end, and return whether it did."""
        until = time.monotonic() + seconds
        while not self.ended() and time.monotonic() < until:
            time.sleep(0.01)
        return self.ended()

    def result(self, printed: bool) -> types.SimpleNamespace:
        """Return E2B's end of the process, with what it printed if *printed*, raising for a
        non-zero exit as the SDK does."""
        code = self._bash.returncode
        exit_code = -1 if code < 0 else code
        stdout, stderr = (bytes(p).decode() for p in self._printed) if printed else ('', '')
        if exit_code:
            raise ExitError(stdout, stderr, exit_code)
        return types.SimpleNamespace(exit_code=0, stdout=stdout, stderr=stderr)

    def kill_script(self) -> None:
        """Kill the script's bash alone: what it started runs on."""
        with contextlib.suppress(ProcessLookupError):
            os.kill(self.pid, signal.SIGKILL)

    def kill_at_deadline(self) -> None:
        """Kill the script's bash alone, as E2B's daemon does at the stream's deadline, and
        end the process there, whatever still holds its output."""
        self.kill_script()
        self._bash.wait()
        self.killed_at_deadline = True

    def stop(self) -> None:
        # macOS refuses to signal a group whose processes have all exited.
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self.pid, signal.SIGKILL)
        self._bash.wait()
        for reader in self._readers:
            reader.join(5)


class Handle:
    """A command's stream, which ends as its *kind* says (see :class:`Client`)."""

    def __init__(
        self, process: Process, kind: str, seconds: float, timeout: float, client: Client
    ) -> None:
        self.pid = process.pid
        self._process, self._kind, self._seconds, self._timeout = process, kind, seconds, timeout
        self._client = client

    def wait(self, **heard: Callable[[str], None]) -> types.SimpleNamespace:
        if self._kind in ('run', 'connect'):  # E2B gives what it printed only to its own stream
            if not self._process.wait(self._timeout):
                if self._kind == 'run':
                    self._client.deadline(self._process)
                raise SlowError('context deadline exceeded')
            return self._process.result(printed=self._kind == 'run')
        if self._kind == 'stall':  # nothing more comes until the SDK gives up at the deadline
            for bring in heard.values():
                bring('part of its output')
            self._client.closed.wait(self._timeout)
            raise SlowError('context deadline exceeded')
        time.sleep(self._seconds)
        if self._kind == 'killed':
            self._process.kill_script()
        if self._kind == 'timeout':
            raise SlowError('context deadline exceeded')
        if self._kind == 'closed':
            raise Exception('Command ended without an end event')  # the SDK's own error
        if self._kind == 'unreachable':
            raise UnreachableError(BAD_GATEWAY)
        raise dropped()


class Client:
    """E2B's client for one sandbox.

    ``plan`` says what E2B does with each command sent, in order, then runs the rest:
    ``refuse`` refuses the connection, ``lost`` answers 502 without starting it, ``hung``
    gives no answer until the SDK gives up at its deadline, starting nothing, ``late`` and
    ``reset`` start it but answer 502 or reset the connection, and ``drop:S``,
    ``timeout:S``, ``closed:S``, ``unreachable:S`` and ``killed:S`` start it and, S seconds
    later, drop its stream, give up on it, end the stream without its end, answer 502 on it,
    or kill its script and drop the stream. ``stall`` starts it and leaves its stream open
    with nothing after part of its output, until the SDK gives up or the test ends. When the
    SDK gives up on one of the rest at its deadline, E2B's daemon kills its script there:
    before exec's next question, or just after E2B answers it unless ``kills_first``.
    ``answers`` answer E2B's questions about processes and files, in order, before E2B does:
    an error is raised, a number is how many seconds E2B gives no answer before the SDK
    times the request out, None is E2B's own answer. ``info`` is what E2B's API says of the
    sandbox, and ``forgets`` makes E2B hold no exit code of a process that ended.
    """

    sandbox_id = 'e2b-local'

    def __init__(self) -> None:
        self.plan: list[str] = []
        self.answers: list[Exception | float | None] = []
        self.info: str | Exception = 'running'
        self.forgets = False
        self.kills_first = True
        self._killing: list[Process] = []  # scripts to kill once E2B answers the next question
        self.processes: dict[int, Process] = {}
        self.closed = threading.Event()
        self.commands = types.SimpleNamespace(run=self.run, list=self.running, connect=self.connect)
        self.files = types.SimpleNamespace(read=self.read)

    def run(self, script: str, *, background: bool, timeout: float, **options: object) -> Handle:
        assert background
        kind, _, seconds = (self.plan.pop(0) if self.plan else 'run').partition(':')
        if kind == 'refuse':
            raise connect_error(ConnectionRefusedError('connection refused'))
        if kind == 'lost':
            raise UnreachableError(BAD_GATEWAY)
        if kind == 'hung':
            self.closed.wait(timeout)
            raise SlowError('context deadline exceeded')
        process = Process(script)
        self.processes[process.pid] = process
        if kind == 'late':
            raise UnreachableError(BAD_GATEWAY)
        if kind == 'reset':
            raise dropped()
        return Handle(process, kind, float(seconds or 0), timeout, self)

    def deadline(self, process: Process) -> None:
        """Kill *process*'s script as E2B's daemon does at its stream's deadline."""
        if self.kills_first:
            process.kill_at_deadline()
        else:
            self._killing.append(process)

    def _answer(self) -> None:
        answer = self.answers.pop(0) if self.answers else None
        if isinstance(answer, float):
            time.sleep(answer)
            answer = SlowError('Request timed out: request_timeout')
        if answer is not None:
            raise answer

    def running(self) -> list[types.SimpleNamespace]:
        self._answer()
        listed = [
            types.SimpleNamespace(pid=pid, args=process.args)
            for pid, process in self.processes.items()
            if not process.ended()
        ]
        while self._killing:
            self._killing.pop().kill_at_deadline()
        return listed

    def connect(self, pid: int, *, timeout: float) -> Handle:
        self._answer()
        process = self.processes.get(pid)
        if process is None or (self.forgets and process.ended()):
            raise sys.modules['e2b'].NotFoundException(f'process with pid {pid} not found')
        return Handle(process, 'connect', 0, timeout, self)

    def read(self, path: str, format: str = 'text', **options: object) -> str | bytes:
        self._answer()
        try:
            data = Path(path).read_bytes()
        except FileNotFoundError:
            raise sys.modules['e2b'].FileNotFoundException(path) from None
        return data if format == 'bytes' else data.decode()

    def get_info(self) -> types.SimpleNamespace:
        if isinstance(self.info, Exception):
            raise self.info
        return types.SimpleNamespace(state=self.info)

    def stop(self) -> None:
        self.closed.set()
        for process in self.processes.values():
            process.stop()


def open_e2b(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[tuple[object, Client]]:
    """Yield an E2B sandbox on the stand-in client, and that client, as a fixture does."""
    client = Client()
    _install(monkeypatch, 'e2b', {
        'ALL_TRAFFIC': '0.0.0.0/0',
        'Sandbox': types.SimpleNamespace(create=lambda **kwargs: client),
        'CommandExitException': ExitError,
        'SandboxException': type('SandboxException', (Exception,), {}),
        'TimeoutException': SlowError,
        'SandboxNotRunningException': StoppedError,
        'SandboxUnreachableException': UnreachableError,
        **e2b_missing(),
    })  # fmt: skip
    module = e2b_sandbox_module(monkeypatch)
    # These commands run on this machine: the boot command must not change its folders, and
    # their records go in a folder of the test's.
    monkeypatch.setattr(module, '_SEAL_ROOT_PATH', 'true')
    monkeypatch.setattr(sys.modules[OUTPUT], 'RECORDS', str(tmp_path / 'records'))
    for name, value in [('_POLL_S', 0.05), ('_BACKOFF_S', 0.1), ('UNREACHABLE_S', 30)]:
        monkeypatch.setattr(sys.modules[RECOVERY], name, value)
    yield module.E2BSandbox(), client
    client.stop()


def fixed_record(box: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Make each command *box* runs keep the same record, and return it."""
    record = str(tmp_path / 'records' / 'fixed')
    monkeypatch.setattr(sys.modules[type(box).__module__], 'new_record', lambda: record)
    return record


def grace(box: object, monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:
    """Make E2B wait *seconds* past a command's deadline before it stops waiting."""
    monkeypatch.setattr(sys.modules[type(box).__module__], '_WAIT_GRACE_S', seconds)


def watched(box: object, monkeypatch: pytest.MonkeyPatch, seconds: float = 0.1) -> None:
    """Make exec ask E2B every *seconds* while a command runs, and the sandbox live 10 s, the
    longest a stream left open can hold up a command with no deadline."""
    monkeypatch.setattr(sys.modules[STREAM], 'WATCH_S', seconds)
    box.lifetime_s, box._expires_at = 10, time.monotonic() + 10
