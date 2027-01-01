"""What a command prints, also once nobody reads that any more: the reader of a pipe has left, or
the terminal is gone."""

from __future__ import annotations

import atexit
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stderr, redirect_stdout, suppress
from typing import Any, TextIO


class _Unread:
    """Stands in for *out*. What that does not take is lost, and whoever prints goes on."""

    def __init__(self, out: TextIO) -> None:
        self._out = out

    def __getattr__(self, name: str) -> Any:
        return getattr(self._out, name)

    def write(self, text: str) -> int:
        with suppress(OSError):
            self._out.write(text)
        return len(text)

    def flush(self) -> None:
        with suppress(OSError):
            self._out.flush()


@contextmanager
def goes_on_unread() -> Iterator[None]:
    """In the block, which runs a command, a line that nobody takes costs nothing else, and the
    command's exit code stays its own."""
    atexit.register(write_the_rest)  # Not here: a stopped command deletes its sandboxes first.
    # A stream that is closed from the start is None, and print() passes over it.
    out, err = (stream and _Unread(stream) for stream in (sys.stdout, sys.stderr))
    with redirect_stdout(out), redirect_stderr(err):
        yield


def say(text: str) -> None:
    """Print *text* on stderr, whether anybody reads that or not."""
    with suppress(OSError, ValueError):
        print(text, file=sys.stderr, flush=True)


def write_the_rest() -> None:
    """Write what is printed and still held back. If that fails, it goes nowhere: Python tries again
    at its end, and then exits with a code of its own."""
    for stream in filter(None, (sys.stdout, sys.stderr)):
        try:
            stream.flush()
        except OSError:
            os.dup2(os.open(os.devnull, os.O_WRONLY), stream.fileno())
