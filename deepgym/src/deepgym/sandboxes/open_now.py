"""The sandboxes that this process has open, so that a command that Ctrl-C ends can delete them."""

from __future__ import annotations

import threading
import time
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from deepgym.exceptions import SandboxError
from deepgym.process_groups import runs_here
from deepgym.sandboxes.protocol import Sandbox
from deepgym.solution_runtime import lock_over_forks
from deepgym.worker_pool import LOOKS_UP_S, WorkerPool

_STARTS_S = 15
"""How long :func:`delete_all` waits for sandboxes that are starting, to delete them too."""

_changed = threading.Condition(lock_over_forks())
# Weak: one that its owner dropped is nobody's to delete here (Daytona's then stops by itself).
_open: weakref.WeakSet[Sandbox] = weakref.WeakSet()
_starting = 0
_refused = False


@contextmanager
def starting() -> Iterator[None]:
    """In the block, a sandbox starts and is given to :func:`add`.

    Raises:
        SandboxError: While :func:`none_starts`.
    """
    global _starting
    with _changed:
        check_not_interrupted()
        _starting += 1
    try:
        yield
    finally:
        with _changed:
            _starting -= 1
            _changed.notify_all()


def opened(start: Callable[[], Sandbox]) -> Sandbox:
    """Return the sandbox that *start* starts, and note that it is open.

    Raises:
        SandboxError: While :func:`none_starts`.
    """
    with starting():
        sandbox = start()
        add(sandbox)
    return sandbox


def add(sandbox: Sandbox) -> None:
    """Note that *sandbox* is open."""
    with _changed:
        _open.add(sandbox)


def discard(sandbox: Sandbox) -> None:
    """Note that *sandbox* is deleted."""
    with _changed:
        _open.discard(sandbox)


def names() -> list[str]:
    """The id of each that is open, and a word for each that is starting."""
    with _changed:
        return [box.id for box in _open] + ['one that was starting'] * _starting


@contextmanager
def none_starts() -> Iterator[None]:
    """In the block, no sandbox starts any more."""
    global _refused
    _refused = True
    try:
        yield
    finally:
        _refused = False


def python_ends() -> None:
    """Have :func:`none_starts` hold from here on."""
    global _refused
    _refused = True


def check_not_interrupted() -> None:
    """For a run that would begin now, as the next of a server's job does, and for a run or a step
    that has just ended: Ctrl-C ends its judge and its sandbox from here, and that looks as if its
    answer had done it.

    Raises:
        SandboxError: While :func:`none_starts`, and in the threads of a pool that Ctrl-C ended.
    """
    runs = runs_here.get()
    if _refused or (runs is not None and runs.cut_off):
        raise SandboxError('The command was interrupted')


def delete_all() -> None:
    """Delete each that is open, and each that is starting once it is open. :func:`names` then has
    those that may still run."""
    until, tried = time.monotonic() + _STARTS_S, set[Sandbox]()
    while True:
        with _changed:
            boxes = set(_open) - tried
            if not boxes:
                if not _starting or time.monotonic() > until:
                    return
                _changed.wait(LOOKS_UP_S)
                continue
        with WorkerPool(max_workers=len(boxes)) as pool:
            for box in boxes:
                pool.submit(box.delete)
        tried |= boxes
