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

A command stays lost if E2B can't say how it ended. That is E2B's failure, so no verdict, unless
the sandbox is measured to be broken (see :mod:`~deepgym.sandboxes.e2b.contact`).
"""

from __future__ import annotations

import re
import time
from collections.abc import Mapping
from concurrent.futures import wait

from e2b import CommandExitException, SandboxUnreachableException, TimeoutException

from deepgym.exceptions import SandboxError, SandboxUnresponsiveError, never_connected
from deepgym.sandboxes.e2b.contact import NO_START_FILES, POLL_S, UNREACHABLE_S, Contact
from deepgym.sandboxes.e2b.exec_output import read_output
from deepgym.sandboxes.e2b.exec_stream import later, watch
from deepgym.sandboxes.e2b.processes import End, UnknownEndError, find, reported_end, state
from deepgym.sandboxes.protocol import TIMEOUT_EXIT_CODES, ExecResult, SandboxTimeoutError

# E2B's exit code for a script that a signal ended, as its own kill at its deadline does.
_KILLED = -1
# The SDK's HTTP client raises a ConnectionError only for a connection it could not make; a
# connection reset or aborted, or a broken pipe, can end a request E2B already got.
_MAYBE_SENT = (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)
# How E2B's daemon begins when it could not start a command, as on a machine that has no room for
# another process, or once the daemon has no file handle left. The SDK calls the first a rate limit,
# and has no error of its own for the second.
_NOT_STARTED = re.compile(
    r'([\w.]+: )?error (starting process|creating (stdio|std\w+) pipes? for command) '
)
# How long E2B may take to report the start of a command, which the SDK bounds only as it does the
# whole command.
_START_S = UNREACHABLE_S


def run(
    contact: Contact,
    script: str,
    record: str,
    *,
    cwd: str | None,
    envs: Mapping[str, str] | None,
    timeout: float | None,
    wait_s: float,
    last: float,
) -> ExecResult:
    """Run *script*, which keeps *record* (see
    :func:`~deepgym.sandboxes.e2b.exec_output.wrapped`), as root in the sandbox of *contact*, and
    return how its program ended: stdout then stderr, and its exit code.

    *timeout* is its deadline, or None. E2B waits *wait_s* seconds for it once sent. The
    sandbox's lifetime ends at *last*, on ``time.monotonic()``'s clock, or somewhat later: a
    command sent after that can still run. It is sent again only while it has not run (see
    :func:`_never_ran`). If E2B loses the stream, gives no answer, or reports the command ended
    and the stream goes silent, see :func:`_recover`.

    Raises:
        SandboxTimeoutError: If it ran past *timeout*.
        SandboxError: Chained to E2B's error, so no verdict, if E2B lost it and can't say
            how it ended, or did not start it for
            :data:`~deepgym.sandboxes.e2b.contact.UNREACHABLE_S` seconds.
        SandboxUnresponsiveError: In its place, if the sandbox is measured to be broken.
        SandboxNotRunningException: E2B's own, if E2B reports the sandbox stopped.
    """
    client = contact.client
    envs = {**(envs or {}), **NO_START_FILES}
    refused = False
    while True:
        start = time.monotonic()
        starting = later(
            lambda: client.commands.run(
                script, background=True, user='root', cwd=cwd, envs=envs, timeout=wait_s
            )
        )
        try:
            if not wait((starting,), _START_S).done:
                raise ConnectionAbortedError(f'E2B reported no start for {_START_S}s')
            handle = starting.result()
            break
        except Exception as exc:
            if (lost := contact.lost(exc)) is None:
                raise
            if not _never_ran(exc):  # E2B may have started it, so it is not sent again
                return _recover(contact, None, record, lost, timeout, wait_s, start, last)
            if not refused:
                contact.lose(lost, 'the command was never started')
                refused = True
            contact.wait()
    contact.on_start()
    end: End | None = None

    def ended() -> bool:
        nonlocal end
        end = reported_end(client, handle.pid, record)
        return end is not None

    out: list[str] = []
    err: list[str] = []
    try:
        result = watch(handle, ended, out, err)
    except CommandExitException as exc:  # E2B raises on any non-zero exit
        result = exc
    except Exception as exc:
        if (lost := contact.lost(exc)) is None:
            raise
        heard = ''.join(out + err)
        return _recover(contact, handle.pid, record, lost, timeout, wait_s, start, last, end, heard)
    printed = result.stdout + result.stderr
    # A slow line can bring the end long after E2B reported it.
    ended_at = time.monotonic() if end is None else end.at
    return _finished(result.exit_code, printed, timeout, ended_at - start)


def _never_ran(exc: BaseException) -> bool:
    """Return True if the command that raised *exc* has not run: E2B's daemon could not start it, or
    E2B never got it, since its connection was never made (see
    :func:`~deepgym.exceptions.never_connected` for other clients' errors)."""
    if _NOT_STARTED.match(str(exc)) or never_connected(exc):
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


def _recover(
    contact: Contact,
    pid: int | None,
    record: str,
    lost: Exception,
    timeout: float | None,
    wait_s: float,
    start: float,
    last: float,
    end: End | None = None,
    heard: str = '',
) -> ExecResult:
    """Return how the command whose stream E2B lost (*lost*) ended, asking E2B about its
    process *pid*: the one E2B reports running its script if None (E2B lost its start).

    E2B is asked every :data:`~deepgym.sandboxes.e2b.contact.POLL_S` seconds while the process
    runs, and for its exit code once it ends, unless it reported its *end* before the stream was
    lost; what it printed is read from *record* then. While E2B gives no news, see
    :class:`~deepgym.sandboxes.e2b.contact.Contact`. *start* is when it was sent, on
    ``time.monotonic()``'s clock.

    The SDK giving up on the stream at its deadline, *wait_s* seconds after *start*, says
    nothing of the command: its output may still have been arriving, long after it ended.

    Raises:
        SandboxTimeoutError: If it has a *timeout* and E2B says it ran on to the stream's
            deadline, before the lifetime ends (*last*): E2B reports it running then or, where
            the SDK gave up there, killed. With what the stream had brought (*heard*), since the
            record of such a command may never finish. Also if coreutils ``timeout`` ended it
            after its own deadline.
        SandboxError: Chained to *lost*, so no verdict, if E2B does not find it after losing
            its start, gives no news of it for
            :data:`~deepgym.sandboxes.e2b.contact.UNREACHABLE_S` seconds, no longer holds its
            exit code or reports it running at the lifetime's end, or its record is incomplete.
        SandboxUnresponsiveError: In its place, if the sandbox is measured to be broken.
        SandboxNotRunningException: E2B's own, if E2B's API reports the sandbox stopped.
    """
    waited = time.monotonic() - start
    unreachable = isinstance(lost, SandboxUnreachableException)
    gave_up = isinstance(lost, TimeoutException) and not unreachable
    what = _what(gave_up, timeout, waited)
    contact.lose(lost, what, start if pid is None else None)
    client = contact.client
    timed_out = timeout is not None and start + wait_s < last  # before the lifetime ends
    until = start + wait_s if timed_out else last
    try:
        if end is None or end.code is None:
            found = pid if pid is not None else contact.ask(lambda: find(client, record))
            contact.on_start()
            asked = time.monotonic()
            while (code := contact.ask(lambda: state(client, found, record))) is None:
                if asked >= until:  # a slow line can bring an answer E2B gave before then
                    if timed_out:
                        raise SandboxTimeoutError(f'command exceeded {timeout}s', heard) from lost
                    raise UnknownEndError("it ran on to the end of the sandbox's lifetime")
                time.sleep(POLL_S)
                asked = time.monotonic()
            end = End(code, time.monotonic())
        if timed_out and gave_up and end.code == _KILLED and end.at >= until:
            # E2B killed it at the stream's deadline, so its record may never finish.
            raise SandboxTimeoutError(f'command exceeded {timeout}s', heard) from lost
        output = contact.ask(lambda: read_output(client, record))
        if output is None:
            raise UnknownEndError('its record is incomplete, so its output is not known')
    except UnknownEndError as why:
        contact.check_running()
        said = f'Lost a command in E2B sandbox {contact.sandbox}: {what}, and {why}'
        if contact.replaced():
            said = f"{said}, and E2B's daemon there is not the one that the sandbox booted with"
            raise SandboxUnresponsiveError(f'{said}: {lost}') from lost
        raise SandboxError(f'{said}: {lost}') from lost
    return _finished(end.code, output, timeout, end.at - start)


def _what(gave_up: bool, timeout: float | None, waited: float) -> str:
    """Say what E2B did to the command's stream, *waited* seconds after exec sent it."""
    if gave_up and timeout is not None and waited < timeout:
        return f"E2B timed out after {waited:.1f}s, before the command's {timeout}s deadline"
    return f'E2B stopped answering after {waited:.1f}s'
