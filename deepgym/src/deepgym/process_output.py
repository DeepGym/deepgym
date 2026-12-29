"""What a program has printed when it ends, whatever it left running.

That can hold the program's output open, so the end of the output says nothing about the program.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import subprocess
import threading
import time
from collections.abc import Callable
from typing import IO

from deepgym.process_groups import ask_to_end, still_ours

_LOOK_S = 0.1
"""How often to look whether a program is done whose output is still open."""
_ENDS_WITHIN_S = 5
"""How long what a program left running may take to end once :func:`ask_to_end` has asked it."""
_PIPE_HOLDS = 1 << 20
"""The most that lies in a pipe: Linux lets only root make one larger, and macOS has 64 KB."""


def output_of(
    leader: subprocess.Popen[str],
    timeout: float,
    is_all: Callable[[str], object] = lambda _: True,
    *,
    lives_on: bool = False,
) -> tuple[str, str]:
    """Return what *leader* of a process group has printed to stdout and stderr when it ends.

    What it left running may hold these open for good, and ``leader.communicate`` alone waits
    until they are closed. If *is_all* says that the stdout so far isn't all, this waits on, as
    long as the group has a process, which may print the rest.

    The group is then asked to end, and gets a moment for it. One that *lives_on* can go on
    printing instead: a thread reads that until nothing holds the pipe, and keeps none of it.

    Raises:
        subprocess.TimeoutExpired: If that isn't so after *timeout* seconds, with what was printed.
    """
    limit = time.monotonic() + timeout
    while True:
        left = limit - time.monotonic()
        try:
            return leader.communicate(timeout=min(left, _LOOK_S))
        except subprocess.TimeoutExpired as exc:
            ended = leader.poll() is not None
            if ended and (is_all(as_text(exc.stdout)) or not still_ours(leader)):
                break
            if left <= _LOOK_S:
                raise
    try:
        return leader.communicate(timeout=0)  # What was printed, if both were closed just now.
    except subprocess.TimeoutExpired as exc:
        printed = _all_from(leader.stdout, exc.stdout), _all_from(leader.stderr, exc.stderr)
    if not lives_on and still_ours(leader):
        ask_to_end(leader.pid)
        with contextlib.suppress(subprocess.TimeoutExpired):
            leader.communicate(timeout=_ENDS_WITHIN_S)
    for pipe in filter(None, (leader.stdout, leader.stderr)):
        if lives_on and not pipe.closed:
            threading.Thread(target=_read_on, args=(pipe,), daemon=True).start()
        else:
            pipe.close()
    return printed


def _all_from(pipe: IO[str] | None, printed: bytes | None) -> str:
    """Return *printed*, which came from *pipe*, and what lies in that, as text."""
    more = _lying_in(pipe.fileno()) if pipe and not pipe.closed else None
    return as_text((printed or b'') + (more or b''))


def _read_on(pipe: IO[str]) -> None:
    """Read *pipe* until nothing holds it any more, and keep nothing."""
    with pipe:
        os.set_blocking(pipe.fileno(), True)
        while os.read(pipe.fileno(), _PIPE_HOLDS):
            pass


def as_text(printed: bytes | bytearray | None) -> str:
    """What a program printed, as text."""
    return (printed or b'').decode('utf-8', errors='replace')


def _lying_in(pipe: int) -> bytes | None:
    """Take what lies in *pipe* now, and don't wait for more. None if nothing holds it any more."""
    os.set_blocking(pipe, False)
    try:
        return os.read(pipe, _PIPE_HOLDS) or None
    except BlockingIOError:
        return b''


class Printed:
    """A pipe for a program's stdout or stderr, read by the running event loop as it comes.

    Give the program :attr:`end`, and close that once it has started. ``asyncio.subprocess.PIPE``
    wouldn't do: with it, some versions of Python take a program for ended only when nothing holds
    the pipe any more.
    """

    def __init__(self) -> None:
        self._pipe, end = os.pipe()
        self.end = open(end, 'wb')
        self._held = True
        self._read = bytearray()

    def __enter__(self) -> Printed:
        asyncio.get_running_loop().add_reader(self._pipe, self._take)
        return self

    def __exit__(self, *_: object) -> None:
        asyncio.get_running_loop().remove_reader(self._pipe)
        os.close(self._pipe)
        self.end.close()

    def _take(self) -> None:
        printed = _lying_in(self._pipe)
        self._read += printed or b''
        if printed is None:
            self._held = False
            asyncio.get_running_loop().remove_reader(self._pipe)  # The loop would call it for good.

    def is_held(self) -> bool:
        """Whether something can still print to it."""
        self._take()
        return self._held

    def text(self) -> str:
        """What was printed until now. Once the program has ended, that is all of its own."""
        self._take()
        return as_text(self._read)


async def async_output_of(
    leader: asyncio.subprocess.Process,
    stdout: Printed,
    stderr: Printed,
    timeout: float,
    is_all: Callable[[str], object],
) -> tuple[str, str]:
    """:func:`output_of` for a *leader* that prints to *stdout* and *stderr*.

    Raises:
        asyncio.TimeoutError: If its output isn't all there after *timeout* seconds.
    """

    def something_holds_them() -> bool:
        return still_ours(leader) and (stdout.is_held() or stderr.is_held())

    async def until_all_is_there() -> tuple[str, str]:
        await leader.wait()
        while not is_all(stdout.text()) and something_holds_them():
            await asyncio.sleep(_LOOK_S)
        return stdout.text(), stderr.text()

    printed = await asyncio.wait_for(until_all_is_there(), timeout)
    if something_holds_them():
        ask_to_end(leader.pid)
    limit = time.monotonic() + _ENDS_WITHIN_S
    while something_holds_them() and time.monotonic() < limit:
        await asyncio.sleep(0.01)
    return printed
