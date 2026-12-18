"""Waiting on an E2B command's stream so that a stream left open does not hold up exec.

A command's stream can stay open with nothing on it after the command has ended, while E2B
lists no such process, until the SDK gives up at the stream's deadline: for a command with no
deadline, the end of the sandbox's lifetime. :func:`watch` reads the stream in a daemon thread
and, while nothing comes, asks every :data:`WATCH_S` seconds, in another, whether the command
still runs. What the stream brings stands as soon as it comes, whatever the question does.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, wait
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from e2b import CommandHandle, CommandResult

WATCH_S = 5.0
"""Seconds between questions while the stream brings nothing, and how long it has to bring
the end once the command is reported ended: together well inside the 30 seconds E2B holds an
ended process's exit code."""

_T = TypeVar('_T')


def watch(handle: CommandHandle, running: Callable[[], bool]) -> CommandResult:
    """Return the end *handle*'s stream brings, asking *running* every :data:`WATCH_S`
    seconds while it brings none.

    Raises:
        ConnectionAbortedError: If *running* says the command ended and its stream brings no
            end :data:`WATCH_S` seconds later. The thread stays on the stream until the SDK
            gives up on it.
        Exception: What the stream raised, as E2B's CommandExitException for a non-zero
            exit, or what *running* raised while the stream had brought nothing.
    """
    stream = _later(handle.wait)
    while not wait((stream,), WATCH_S).done:
        question = _later(running)
        wait((stream, question), return_when=FIRST_COMPLETED)
        if stream.done():  # the stream's outcome, and when it came, stand
            break
        if not question.result() and not wait((stream,), WATCH_S).done:
            raise ConnectionAbortedError('E2B reports it ended, but its stream brought no end')
    return stream.result()


def _later(call: Callable[[], _T]) -> Future[_T]:
    """Return a future of what *call* returns or raises, called in a daemon thread."""
    outcome: Future[_T] = Future()

    def settle() -> None:
        try:
            outcome.set_result(call())
        except Exception as exc:  # outcome.result() raises it in the caller's thread
            outcome.set_exception(exc)

    threading.Thread(target=settle, daemon=True).start()
    return outcome
