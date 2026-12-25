"""Running an E2B command so that a stream E2B loses does not lose its result.

E2B streams a command's output and its end over one long request. A proxy or load balancer
can end that request while the command runs on, E2B's front end can answer it with a 502,
503 or 504 page, the SDK can give up early, and the stream can stay open past the command's
end (see :mod:`~deepgym.sandboxes.e2b.exec_stream`). E2B's daemon keeps the command running
when its stream ends, and keeps a process's exit code for 30 seconds after it ends. So
:func:`run` starts each command in the background, which gives its process id, and when the
stream is lost asks E2B about that process until it ends. Whether the command runs and how
it ended come from E2B, never from a file in the sandbox. Only what it printed comes from
the sandbox (see :mod:`~deepgym.sandboxes.e2b.exec_output`).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple, TypeVar

from e2b import (
    CommandExitException,
    NotFoundException,
    SandboxNotFoundException,
    SandboxNotRunningException,
    SandboxUnreachableException,
    TimeoutException,
)

from deepgym.exceptions import SandboxError, is_infrastructure_failure, never_connected
from deepgym.sandboxes.e2b.exec_output import read_output, runs
from deepgym.sandboxes.e2b.exec_stream import watch
from deepgym.sandboxes.protocol import TIMEOUT_EXIT_CODES, ExecResult, SandboxTimeoutError

if TYPE_CHECKING:
    from e2b import Sandbox as E2BClient

UNREACHABLE_S = 600
"""How long E2B may give no news of a command, while its API does not report the sandbox
stopped, before it counts as unreachable: far past the 30 s a 502 from E2B's front end asks."""

# Seconds between questions to E2B about a lost command while it runs.
_POLL_S = 1.0
# The longest wait between tries while E2B gives no news, well inside its 30 s exit code hold.
_BACKOFF_S = 5.0
# Seconds one request for the exit code of an ended process may take.
_CONNECT_S = 10
# E2B's exit code for a script that a signal ended, as its own kill at its deadline does.
_KILLED = -1
# The SDK's HTTP client raises a ConnectionError only for a connection it could not make; a
# connection reset or aborted, or a broken pipe, can end a request E2B already got.
_MAYBE_SENT = (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)

_T = TypeVar('_T')


class _UnknownEndError(Exception):
    """Why neither E2B nor the sandbox can say how a lost command ended."""


class _End(NamedTuple):
    """A command's end as E2B reported it, while its output could still be arriving."""

    code: int | None
    """Its exit code, which E2B holds for 30 seconds only; None if E2B did not have it."""

    at: float
    """When E2B reported it, on ``time.monotonic()``'s clock."""


def run(
    client: E2BClient,
    script: str,
    record: str,
    *,
    sandbox: str,
    cwd: str | None,
    envs: dict[str, str] | None,
    timeout: float | None,
    wait_s: float,
    last: float,
) -> ExecResult:
    """Run *script*, which keeps *record* (see
    :func:`~deepgym.sandboxes.e2b.exec_output.wrapped`), as root in sandbox *sandbox*, and
    return how its program ended: stdout then stderr, and its exit code.

    *timeout* is its deadline, or None. E2B waits *wait_s* seconds for it once sent, and the
    sandbox's lifetime ends at *last*, on ``time.monotonic()``'s clock. It is sent again
    only while E2B never got it: its connection was never made. If E2B loses the stream, gives
    no answer, or reports the command ended and the stream goes silent, see :func:`_recover`.

    Raises:
        SandboxTimeoutError: If it ran past *timeout*.
        SandboxError: Chained to E2B's error, so no verdict, if E2B lost it and can't say
            how it ended, or took no connection for :data:`UNREACHABLE_S` seconds.
        SandboxNotRunningException: E2B's own, if E2B reports the sandbox stopped.
    """
    refused: _Contact | None = None
    while True:
        start = time.monotonic()
        try:
            handle = client.commands.run(
                script, background=True, user='root', cwd=cwd, envs=envs, timeout=wait_s
            )
            break
        except Exception as exc:
            if not _lost_stream(exc):
                raise
            if not _never_sent(exc):  # E2B may have started it, so it is not sent again
                return _recover(client, None, record, exc, sandbox, timeout, wait_s, start, last)
            refused = refused or _Contact(client, sandbox, exc, 'E2B took no connection')
            refused.wait()
    end: _End | None = None

    def ended() -> bool:
        nonlocal end
        end = _reported_end(client, handle.pid, record)
        return end is not None

    try:
        result = watch(handle, ended)
    except CommandExitException as exc:  # E2B raises on any non-zero exit
        result = exc
    except Exception as exc:
        if not _lost_stream(exc):
            raise
        return _recover(client, handle.pid, record, exc, sandbox, timeout, wait_s, start, last, end)
    printed = result.stdout + result.stderr
    # A slow line can bring the end long after E2B reported it.
    ended_at = time.monotonic() if end is None else end.at
    return _finished(result.exit_code, printed, timeout, ended_at - start)


def _lost_stream(exc: Exception) -> bool:
    """Return True if *exc*, raised by E2B for a command, leaves its end unknown: E2B timed
    out, the network or E2B failed, or the stream ended with no end (the SDK's bare Exception
    for that alone), and E2B did not report the sandbox stopped."""
    if isinstance(exc, SandboxNotRunningException):
        return False
    return is_infrastructure_failure(exc) or type(exc) is Exception


def _never_sent(exc: BaseException) -> bool:
    """Return True if E2B never got the request that raised *exc*: its connection was never
    made (see :func:`~deepgym.exceptions.never_connected` for other clients' errors)."""
    if never_connected(exc):
        return True
    cause: BaseException | None = exc
    while cause is not None:
        if isinstance(cause, ConnectionError) and not isinstance(cause, _MAYBE_SENT):
            return True
        cause = cause.__cause__
    return False


def _finished(exit_code: int, output: str, timeout: float | None, elapsed: float) -> ExecResult:
    """Return how a command ended, *elapsed* seconds after it was sent.

    Raises:
        SandboxTimeoutError: With *output*, if it ended with an exit of coreutils ``timeout``
            once its deadline passed: it ran past *timeout*.
    """
    if timeout and exit_code in TIMEOUT_EXIT_CODES and elapsed >= timeout:
        raise SandboxTimeoutError(f'command exceeded {timeout}s', output)
    return ExecResult(exit_code, output)


class _Contact:
    """E2B's news of one command: when it last came, and the wait before asking again while
    none comes, which doubles up to :data:`_BACKOFF_S`."""

    def __init__(self, client: E2BClient, sandbox: str, lost: Exception, what: str) -> None:
        self._client, self._sandbox = client, sandbox
        self._lost, self._what = lost, what
        self._heard = time.monotonic()
        self._delay = _POLL_S

    def ask(self, question: Callable[[], _T]) -> _T:
        """Return E2B's answer to *question*, asking again while E2B gives none."""
        while True:
            try:
                answer = question()
            except Exception as exc:
                if not _lost_stream(exc):
                    raise
                self.wait()
            else:
                self._heard, self._delay = time.monotonic(), _POLL_S
                return answer

    def wait(self) -> None:
        """Wait to ask E2B again.

        Raises:
            SandboxNotRunningException: E2B's own, if E2B's API reports the sandbox stopped.
            SandboxError: Chained to the lost stream, so no verdict, once E2B has given no
                news of the command for :data:`UNREACHABLE_S` seconds.
        """
        _check_running(self._client, self._sandbox)
        if time.monotonic() - self._heard >= UNREACHABLE_S:
            raise SandboxError(
                f'E2B sandbox {self._sandbox} is not reachable: {self._what}, and E2B gave no '
                f'news of the command for {UNREACHABLE_S}s: {self._lost}'
            ) from self._lost
        time.sleep(self._delay)
        self._delay = min(self._delay * 2, _BACKOFF_S)


def _recover(
    client: E2BClient,
    pid: int | None,
    record: str,
    lost: Exception,
    sandbox: str,
    timeout: float | None,
    wait_s: float,
    start: float,
    last: float,
    end: _End | None = None,
) -> ExecResult:
    """Return how the command whose stream E2B lost (*lost*) ended, asking E2B about its
    process *pid*: the one E2B reports running its script if None (E2B lost its start).

    E2B is asked every :data:`_POLL_S` seconds while the process runs, and for its exit code
    once it ends, unless it reported its *end* before the stream was lost; what it printed is
    read from *record* then. While E2B gives no news, see :class:`_Contact`. *start* is when
    it was sent, on ``time.monotonic()``'s clock.

    The SDK giving up on the stream at its deadline, *wait_s* seconds after *start*, says
    nothing of the command: its output may still have been arriving, long after it ended.

    Raises:
        SandboxTimeoutError: If it has a *timeout* and E2B says it ran on to the stream's
            deadline, before the lifetime ends (*last*): E2B reports it running then or, where
            the SDK gave up there, killed. Also if coreutils ``timeout`` ended it after its
            own deadline.
        SandboxError: Chained to *lost*, so no verdict, if E2B does not find it after losing
            its start, gives no news of it for :data:`UNREACHABLE_S` seconds, no longer holds
            its exit code or reports it running at the lifetime's end, or its record is incomplete.
        SandboxNotRunningException: E2B's own, if E2B's API reports the sandbox stopped.
    """
    if type(lost) is Exception:  # the SDK's error for a stream with no end: E2B's failure
        lost.__cause__ = ConnectionAbortedError("E2B ended the command's stream early")
    waited = time.monotonic() - start
    unreachable = isinstance(lost, SandboxUnreachableException)
    gave_up = isinstance(lost, TimeoutException) and not unreachable
    what = _what(gave_up, timeout, waited)
    contact = _Contact(client, sandbox, lost, what)
    timed_out = timeout is not None and start + wait_s < last  # before the lifetime ends
    until = start + wait_s if timed_out else last
    try:
        if end is None or end.code is None:
            found = pid if pid is not None else contact.ask(lambda: _find(client, record))
            asked = time.monotonic()
            while (code := contact.ask(lambda: _state(client, found, record))) is None:
                if asked >= until:  # a slow line can bring an answer E2B gave before then
                    if timed_out:
                        raise SandboxTimeoutError(f'command exceeded {timeout}s') from lost
                    raise _UnknownEndError("it ran on to the end of the sandbox's lifetime")
                time.sleep(_POLL_S)
                asked = time.monotonic()
            end = _End(code, time.monotonic())
        if timed_out and gave_up and end.code == _KILLED and end.at >= until:
            # E2B killed it at the stream's deadline, so its record may never finish.
            raise SandboxTimeoutError(f'command exceeded {timeout}s') from lost
        output = contact.ask(lambda: read_output(client, record))
        if output is None:
            raise _UnknownEndError('its record is incomplete, so its output is not known')
    except _UnknownEndError as why:
        _check_running(client, sandbox)
        raise SandboxError(
            f'Lost a command in E2B sandbox {sandbox}: {what}, and {why}: {lost}'
        ) from lost
    return _finished(end.code, output, timeout, end.at - start)


def _what(gave_up: bool, timeout: float | None, waited: float) -> str:
    """Say what E2B did to the command's stream, *waited* seconds after exec sent it."""
    if gave_up and timeout is not None and waited < timeout:
        return f"E2B timed out after {waited:.1f}s, before the command's {timeout}s deadline"
    return f'E2B stopped answering after {waited:.1f}s'


def _check_running(client: E2BClient, sandbox: str) -> None:
    """Raise E2B's SandboxNotRunningException if E2B's API reports the sandbox gone or not
    running. An API that gives no answer reports nothing."""
    try:
        state = client.get_info().state
    except SandboxNotFoundException as exc:
        raise SandboxNotRunningException(f'E2B reports sandbox {sandbox} gone') from exc
    except Exception:
        return
    if state != 'running':
        state = getattr(state, 'value', state)
        raise SandboxNotRunningException(f'E2B reports sandbox {sandbox} {state}')


def _reported_end(client: E2BClient, pid: int, record: str) -> _End | None:
    """Return the end E2B reports of the script that keeps *record*, process *pid*, or None
    while it runs.

    Raises:
        ConnectionAbortedError: If E2B gives no answer: no news, which :func:`_recover` never
            reads as the SDK giving up.
    """
    try:
        code = _state(client, pid, record)
    except _UnknownEndError:  # it ended, and only its stream can still say how
        return _End(None, time.monotonic())
    except Exception as exc:
        if _lost_stream(exc):
            raise ConnectionAbortedError(f'E2B gave no answer on whether it runs: {exc}') from exc
        raise
    return None if code is None else _End(code, time.monotonic())


def _find(client: E2BClient, record: str) -> int:
    """Return the id of the process E2B reports running the script that keeps *record*.

    Raises:
        _UnknownEndError: If E2B reports none: it may have run and ended.
    """
    for process in client.commands.list():
        if runs(process, record):
            return process.pid
    raise _UnknownEndError('E2B reports no such command running, so it may have run already')


def _state(client: E2BClient, pid: int, record: str) -> int | None:
    """Return process *pid*'s exit code if E2B reports it ended, or None while it runs.

    Raises:
        _UnknownEndError: If E2B no longer holds its exit code, or the id is another command's.
    """
    for process in client.commands.list():
        if process.pid == pid:
            if not runs(process, record):
                raise _UnknownEndError(f'its process id {pid} belongs to another command now')
            return None
    try:
        return client.commands.connect(pid, timeout=_CONNECT_S).wait().exit_code
    except CommandExitException as exc:
        return exc.exit_code
    except NotFoundException as exc:
        raise _UnknownEndError('E2B no longer holds its exit code') from exc
