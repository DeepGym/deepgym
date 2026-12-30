"""The sandboxes that this process has open, so that Ctrl-C can end them with what it ends."""

from __future__ import annotations

import atexit
import os
import threading
import time
import weakref
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, suppress

from deepgym.exceptions import SandboxError
from deepgym.process_groups import Runs, runs_here
from deepgym.sandboxes.protocol import Sandbox
from deepgym.solution_runtime import lock_over_forks
from deepgym.worker_pool import LOOKS_UP_S

_STARTS_S = 15
"""How long the end of a program waits for sandboxes that are starting, to delete them too."""

_changed = threading.Condition(lock_over_forks())
# Weak: one that its owner dropped is nobody's to delete here (Daytona's then stops by itself).
_open: weakref.WeakKeyDictionary[Sandbox, Runs | None] = weakref.WeakKeyDictionary()
"""Those that are open, and of which pool's :class:`Runs` each is one."""
_starting: list[Runs | None] = []
"""Of which one each is that is starting."""
_deletions: weakref.WeakKeyDictionary[Sandbox, threading.Thread] = weakref.WeakKeyDictionary()
_refused = False


def _forget() -> None:
    _open.clear()
    _starting.clear()


if hasattr(os, 'register_at_fork'):  # Those of its parent are not a child's to delete.
    os.register_at_fork(after_in_child=_forget)


@contextmanager
def starting() -> Iterator[None]:
    """In the block, a sandbox starts and is given to :func:`add`.

    Raises:
        SandboxError: While :func:`none_starts`.
    """
    runs = runs_here.get()
    with _changed:
        check_not_interrupted()
        _starting.append(runs)
        if runs is not None:
            # The last function to be registered runs first. A provider's client can have one too.
            atexit.unregister(_delete_the_rest)
            atexit.register(_delete_the_rest)
    try:
        yield
    finally:
        with _changed:
            _starting.remove(runs)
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
    """Note that *sandbox* is open, or delete it if Ctrl-C ended its run while it started.

    Raises:
        SandboxError: If so.
    """
    runs = runs_here.get()
    with _changed:
        _open[sandbox] = runs
    if runs is not None and runs.cut_off:
        _delete([sandbox])
        check_not_interrupted()


def discard(sandbox: Sandbox) -> None:
    """Note that *sandbox* is deleted."""
    with _changed:
        _open.pop(sandbox, None)


def names() -> list[str]:
    """The id of each that is open, and a word for each that is starting."""
    with _changed:
        return [box.id for box in _open] + ['one that was starting'] * len(_starting)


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


def end(runs: Runs) -> None:
    """End what the threads of *runs* have at work: kill their process groups, and start to delete
    their sandboxes. They start none any more."""
    runs.end()
    with _changed:
        boxes = [box for box, its in _open.items() if its is runs]
    for box in boxes:
        _deletion_of(box)


def _deletion_of(sandbox: Sandbox) -> threading.Thread:
    """The thread that deletes *sandbox*. If one has failed to, there is a new one. If none can
    start, this one has done it by then."""
    with _changed:
        deletion = _deletions.get(sandbox)
        if deletion is not None and deletion.is_alive():
            return deletion
        deletion = _deletions[sandbox] = threading.Thread(target=sandbox.delete)
        with suppress(RuntimeError):
            deletion.start()
            return deletion
    # Python 3.12.0 to 3.12.2 starts none once it ends, and a machine can have too many.
    deletion.run()
    return deletion


def _delete(boxes: Iterable[Sandbox]) -> None:
    """Delete *boxes*, all at once, and wait for that."""
    for deletion in [_deletion_of(box) for box in boxes]:
        while deletion.is_alive():
            deletion.join(LOOKS_UP_S)


def _delete_the_rest() -> None:
    """Delete what the threads of pools have open as Python ends. It has waited for these threads,
    unless Ctrl-C was pressed again. A command has deleted all by itself."""
    with _changed:
        left = any(_starting) or any(_open.values())
    if left and not _refused:
        python_ends()
        delete_all(of_pools=True)


def delete_all(*, of_pools: bool = False) -> None:
    """Delete each that is open, and each that is starting once it is open, or only those that the
    threads *of_pools* start. :func:`names` then has those that may still run."""
    until, tried = time.monotonic() + _STARTS_S, set[Sandbox]()
    while True:
        with _changed:
            boxes = {box for box, runs in _open.items() if runs or not of_pools} - tried
            if not boxes:
                starts = any(_starting) if of_pools else _starting
                if not starts or time.monotonic() > until:
                    return
                _changed.wait(LOOKS_UP_S)
                continue
        _delete(boxes)
        tried |= boxes
