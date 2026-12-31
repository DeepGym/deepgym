"""A stand-in E2B SDK that runs each command's script in this machine's bash and answers for
its process as E2B's daemon does. The process runs on when its stream ends, and what it
prints with no client listening is lost. It ends once its script and every holder of its
output pipes are done, or once the daemon kills the script's bash alone at the stream's
deadline, and E2B holds its exit code (-1 if a signal ended the script) until the test makes
E2B forget it.

All of it goes by a clock of the test's, and so do DeepGym's own modules for E2B: see
:mod:`tests.e2b_clock`. A test takes its ``time`` from there too."""

from __future__ import annotations

import sys
import types
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from types import MappingProxyType

import pytest

from deepgym.exceptions import (
    SandboxError,
    SandboxUnresponsiveError,
    is_infrastructure_failure,
)
from deepgym.sandboxes import protocol
from tests.e2b_clock import Clock, time
from tests.e2b_process import ExitError, Process, SandboxException
from tests.test_sandboxes import _install, e2b_missing, e2b_sandbox_module

BAD_GATEWAY = '502 Server Error: Bad Gateway. Please try again in 30 seconds.'
NOT_FOUND = 'The sandbox was not found'
CONTACT = 'deepgym.sandboxes.e2b.contact'
OUTPUT = 'deepgym.sandboxes.e2b.exec_output'
PROCESSES = 'deepgym.sandboxes.e2b.processes'
RECOVERY = 'deepgym.sandboxes.e2b.exec_record'
STREAM = 'deepgym.sandboxes.e2b.exec_stream'


class SlowError(SandboxException):
    """E2B's TimeoutException."""


class UnreachableError(SlowError):
    """E2B's SandboxUnreachableException, which its front end's 502 page becomes."""


class StoppedError(SlowError):
    """E2B's SandboxNotRunningException."""


class ConnectError(Exception):
    """connectrpc's error, which the SDK raises with the connection's error as its cause."""


def connect_error(cause: OSError) -> ConnectError:
    """The SDK's error for a request that failed for *cause*."""
    error = ConnectError(str(cause))
    error.__cause__ = cause
    return error


def dropped() -> ConnectError:
    """The error of a stream a proxy ended."""
    return connect_error(ConnectionResetError('peer closed connection without TLS close_notify'))


def page() -> Exception:
    """The SDK's error for an HTTP status that it has no error of its own for, as a 500 of E2B's
    front end."""
    return sys.modules['e2b'].SandboxException('Code.INTERNAL: <html><h1>Server Error</h1></html>')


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
                    self._brings_a_part(heard)
                    self._client.deadline(self._process)
                raise SlowError('context deadline exceeded')
            return self._process.result(printed=self._kind == 'run')
        if self._kind == 'stall':  # nothing more comes until the SDK gives up at the deadline
            self._brings_a_part(heard)
            self._client.clock.sleep(self._timeout)
            raise SlowError('context deadline exceeded')
        self._client.clock.sleep(self._seconds)
        if self._kind == 'killed':
            self._process.kill_script()
        if self._kind == 'timeout':
            raise SlowError('context deadline exceeded')
        if self._kind == 'closed':
            raise Exception('Command ended without an end event')  # the SDK's own error
        if self._kind == 'unreachable':
            raise UnreachableError(BAD_GATEWAY)
        if self._kind == 'unfound':
            raise StoppedError(NOT_FOUND)
        if self._kind == 'paged':
            raise page()
        raise dropped()

    def _brings_a_part(self, heard: Mapping[str, Callable[[str], None]]) -> None:
        """Bring part of its output, that on stderr first."""
        for name in sorted(heard):
            heard[name](f'part of {name}\n')


class Client:
    """E2B's client for one sandbox.

    ``plan`` says what E2B does with each command sent, in order, then runs the rest:

    * It starts nothing: ``refuse`` refuses the connection, ``full`` and ``handles`` have no room
      for another process or no file handle for it, ``lost`` answers 502, ``page`` a page,
      ``missing`` does not find the sandbox, and ``hung`` gives no answer until the SDK gives up
      at the command's deadline.
    * It starts it, but ``late`` answers 502, ``reset`` resets the connection, and ``mute`` says
      nothing until the SDK gives up.
    * It starts it and, S seconds later, ``drop:S`` drops its stream, ``timeout:S`` gives up on
      it, ``closed:S`` ends it without its end, ``unreachable:S``, ``paged:S`` and ``unfound:S``
      answer 502 or a page on it or do not find the sandbox, and ``killed:S`` kills its script
      and drops the stream. ``stall`` leaves it open with nothing after part of its output, until
      the SDK gives up or the test ends.

    When the SDK gives up on one of the rest at its deadline, E2B's daemon kills its script there:
    before exec's next question, or just after E2B answers it unless ``kills_first``.
    ``answers`` answer E2B's questions about processes and files, in order, before E2B does: an
    error is raised, a number is how many seconds E2B gives no answer before the SDK times the
    request out, at the request's own limit at the latest, None is E2B's own answer. A command in
    the foreground is such a question. ``info`` is what E2B's API says of the sandbox,
    ``forgets`` makes E2B hold no exit code of a process that ended, and ``daemon`` is the process
    id of E2B's daemon. Each request but the one for the sandbox has to name its limit.
    """

    sandbox_id = 'e2b-local'

    def __init__(self, clock: Clock, folder: Path) -> None:
        self.clock, self._folder = clock, folder
        self.plan: list[str] = []
        self.answers: list[Exception | float | None] = []
        self.info: str | Exception = 'running'
        self.forgets = False
        self.daemon = 326
        self.kills_first = True
        self._killing: list[Process] = []  # scripts to kill once E2B answers the next question
        self.processes: dict[int, Process] = {}
        self.deleted: list[str] = []  # for the snapshots that a test has it delete
        self.commands = types.SimpleNamespace(run=self.run, list=self.running, connect=self.connect)
        self.files = types.SimpleNamespace(read=self.read)

    def run(
        self,
        script: str,
        *,
        background: bool = False,
        envs: Mapping[str, str] = MappingProxyType({}),
        timeout: float,
        **options: object,
    ) -> Handle | types.SimpleNamespace:
        # The parent of these is the test's own process, which can't restart.
        script = script.replace('$PPID', str(self.daemon))
        if not background:
            self._answer(timeout)
            process = Process(script, self.clock, self._folder, envs)
            self.processes[process.pid] = process
            process.wait(timeout)
            return process.result(printed=True)
        kind, _, seconds = (self.plan.pop(0) if self.plan else 'run').partition(':')
        if kind == 'refuse':
            raise connect_error(ConnectionRefusedError('connection refused'))
        if kind == 'full':
            said = f"error starting process '{script}': resource temporarily unavailable"
            raise sys.modules['e2b'].RateLimitException(f'{said}: Rate limit exceeded')
        if kind == 'handles':
            pipes = seconds or 'stdio pipes'  # as E2B's daemons word it, the newer and the older
            said = f"error creating {pipes} for command '{script}': too many open files"
            raise sys.modules['e2b'].SandboxException(f'Code.INTERNAL: {said}')
        if kind == 'lost':
            raise UnreachableError(BAD_GATEWAY)
        if kind == 'page':
            raise page()
        if kind == 'missing':
            raise StoppedError(NOT_FOUND)
        if kind == 'hung':
            self.clock.sleep(timeout)
            raise SlowError('context deadline exceeded')
        process = Process(script, self.clock, self._folder, envs)
        self.processes[process.pid] = process
        if kind == 'mute':
            self.clock.sleep(timeout)
            raise SlowError('context deadline exceeded')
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

    def _answer(self, limit: float) -> None:
        answer = self.answers.pop(0) if self.answers else None
        if isinstance(answer, float):
            self.clock.sleep(min(answer, limit))
            answer = SlowError('Request timed out: request_timeout')
        if answer is not None:
            raise answer

    def running(self, *, request_timeout: float) -> list[types.SimpleNamespace]:
        self._answer(request_timeout)
        listed = [
            types.SimpleNamespace(pid=pid, args=process.args)
            for pid, process in self.processes.items()
            if not process.ended()
        ]
        while self._killing:
            self._killing.pop().kill_at_deadline()
        return listed

    def connect(self, pid: int, *, timeout: float) -> Handle:
        self._answer(timeout)
        process = self.processes.get(pid)
        if process is None or (self.forgets and process.ended()):
            raise sys.modules['e2b'].NotFoundException(f'process with pid {pid} not found')
        return Handle(process, 'connect', 0, timeout, self)

    def read(
        self, path: str, format: str = 'text', *, user: str, request_timeout: float
    ) -> str | bytes:
        self._answer(request_timeout)
        try:
            data = Path(path).read_bytes()
        except FileNotFoundError:
            raise sys.modules['e2b'].FileNotFoundException(path) from None
        return data if format == 'bytes' else data.decode()

    def get_info(self, *, request_timeout: float) -> types.SimpleNamespace:
        if isinstance(self.info, Exception):
            raise self.info
        return types.SimpleNamespace(state=self.info)

    def stop(self) -> None:
        self.clock.close()
        for process in self.processes.values():
            process.stop()


def open_e2b(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[tuple[object, Client]]:
    """Yield an E2B sandbox on the stand-in client, and that client, as a fixture does."""
    time.clock = clock = Clock()
    asleep = tmp_path / 'asleep'
    asleep.mkdir(parents=True)
    client = Client(clock, asleep)
    _install(monkeypatch, 'e2b', {
        'ALL_TRAFFIC': '0.0.0.0/0',
        'Sandbox': types.SimpleNamespace(create=lambda **kwargs: client),
        'CommandExitException': ExitError,
        'SandboxException': SandboxException,
        'TimeoutException': SlowError,
        'RateLimitException': type('RateLimitException', (SandboxException,), {}),
        'SandboxNotRunningException': StoppedError,
        'SandboxUnreachableException': UnreachableError,
        **e2b_missing(SandboxException),
    })  # fmt: skip
    module = e2b_sandbox_module(monkeypatch)
    # These commands run on this machine: the boot command must not change its folders, and
    # their records go in a folder of the test's.
    monkeypatch.setattr(module, 'SEAL', 'echo "daemon $PPID"')
    monkeypatch.setattr(sys.modules[OUTPUT], 'RECORDS', str(tmp_path / 'records'))
    for name, value in [('POLL_S', 0.05), ('_BACKOFF_S', 0.1), ('UNREACHABLE_S', 30)]:
        monkeypatch.setattr(sys.modules[CONTACT], name, value)
    monkeypatch.setattr(sys.modules[RECOVERY], 'POLL_S', 0.05)
    parts = [sys.modules[name] for name in (CONTACT, RECOVERY, PROCESSES)]
    for user in (module, module.leftovers, protocol, *parts):
        monkeypatch.setattr(user, 'time', clock)
    for name in (RECOVERY, STREAM):
        monkeypatch.setattr(sys.modules[name], 'wait', clock.wait)
    monkeypatch.setattr(sys.modules[STREAM], 'threading', clock)
    yield module.E2BSandbox(), client
    client.stop()


def open_touched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[tuple[object, Client]]:
    """As :func:`open_e2b`, but something of the policy has run in the sandbox, and E2B works for
    any other."""
    for box, client in open_e2b(monkeypatch, tmp_path):
        box.policy_ran, box._works = True, lambda: True
        yield box, client


def lost_in(box: object, command: str, timeout: float = 30) -> SandboxError:
    """The error of *command* in *box*, which has no result: the policy's doing if the sandbox is
    measured to be broken, and else none of it."""
    with pytest.raises(SandboxError) as lost:
        box.exec(command, timeout=timeout)
    broke = isinstance(lost.value, SandboxUnresponsiveError)
    assert is_infrastructure_failure(lost.value) is not broke
    return lost.value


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
