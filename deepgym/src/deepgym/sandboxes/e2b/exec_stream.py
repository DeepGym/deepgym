"""Waiting on an E2B command's stream so that a stream left open does not hold up exec.

A command's stream can stay open with nothing on it after the command has ended, while E2B
lists no such process, until the SDK gives up at the stream's deadline: for a command with no
deadline, the end of the sandbox's lifetime. :func:`watch` reads the stream in a daemon thread
and asks every :data:`WATCH_S` seconds, in another, whether the command ended. A long output can
still be arriving then, so the stream is given up only once it brings nothing more. What the
stream brings stands as soon as it comes, whatever the question does.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, wait
from functools import partial
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from e2b import CommandHandle, CommandResult

WATCH_S = 5.0
"""Seconds between questions while the command runs, well inside the 30 seconds E2B holds an
ended process's exit code, and how long its stream may bring nothing once it is reported ended."""

_T = TypeVar('_T')


def watch(
    handle: CommandHandle, ended: Callable[[], bool], out: list[str], err: list[str]
) -> CommandResult:
    """Return the end *handle*'s stream brings, asking *ended* every :data:`WATCH_S` seconds
    until it says that the command ended. What the command prints also goes to *out* and *err*
    as it arrives, for the caller of a stream that brings no end.

    *ended* raises ConnectionAbortedError if E2B gives no answer.

    Raises:
        ConnectionAbortedError: If *ended* says the command ended and its stream then brings
            neither output nor its end for :data:`WATCH_S` seconds, or if E2B gives no answer
            while the stream brings nothing. The thread stays on the stream until the SDK
            gives up on it.
        Exception: What the stream raised, as E2B's CommandExitException for a non-zero
            exit, or what else *ended* raised.
    """
    output = threading.Event()  # set by whatever the command printed as it arrives

    def heard(to: list[str], text: str) -> None:
        to.append(text)
        output.set()

    stream = later(
        lambda: handle.wait(on_stdout=partial(heard, out), on_stderr=partial(heard, err))
    )
    over = False
    while not wait((stream,), WATCH_S).done:
        if not over:
            question = later(ended)
            wait((stream, question), return_when=FIRST_COMPLETED)
            if stream.done():  # the stream's outcome, and when it came, stand
                break
            try:
                over = question.result()
            except ConnectionAbortedError:
                if not output.is_set():
                    raise
        elif not output.is_set():
            raise ConnectionAbortedError('E2B reports it ended, but its stream brought no end')
        output.clear()
    return stream.result()


def later(call: Callable[[], _T]) -> Future[_T]:
    """Return a future of what *call* returns or raises, called in a daemon thread."""
    outcome: Future[_T] = Future()

    def settle() -> None:
        try:
            outcome.set_result(call())
        except Exception as exc:  # outcome.result() raises it in the caller's thread
            outcome.set_exception(exc)

    threading.Thread(target=settle, daemon=True).start()
    return outcome
