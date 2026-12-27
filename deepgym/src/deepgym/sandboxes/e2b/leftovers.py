"""What E2B still has of this process's when Python ends: a sandbox whose creation or deletion got
no answer, one that E2B's client asked for twice, and a snapshot that could not be deleted."""

from __future__ import annotations

import atexit
import contextlib
import logging
import os
import signal
import time
from collections.abc import Iterator
from uuid import uuid4

from e2b import Sandbox as E2BClient
from e2b import SandboxQuery

from deepgym.error_text import error_text

logger = logging.getLogger(__name__)

LABEL, NAME = 'deepgym_process', 'deepgym_sandbox'
# How long all of that may take.
_END_S = 15
# E2B lists a new sandbox this long after the request for it at the latest.
_LISTED_S = 2
_BORN = uuid4().hex

# When each process here last asked for a sandbox, by its label. A forked one has its own.
_asked: dict[str, float] = {}
# The names of the sandboxes that this process asked for. Another one can have the same label: a
# copy of this machine with its memory, or a fork that gets the number of one that ended.
_names: set[str] = set()
# The sandboxes that a caller holds open, by id.
held: set[str] = set()
# The snapshots whose deletion failed, or was interrupted, by name.
_snapshots: set[str] = set()


def _process() -> str:
    return f'{_BORN}-{os.getpid()}'


def asked() -> dict[str, str]:
    """Note that this process asks for a sandbox, and return the labels that it needs."""
    process, name = _process(), uuid4().hex
    _asked[process] = time.monotonic()
    _names.add(name)
    return {NAME: name, LABEL: process}


def delete_snapshot(name: str) -> None:
    """Delete the snapshot *name*, if there is one; errors are logged. A transient failure gets
    one more try, and a last one when Python ends."""
    _snapshots.add(name)
    for attempt in (1, 2):
        try:
            E2BClient.delete_snapshot(name)
            _snapshots.discard(name)
            break
        except Exception:
            logger.warning('Failed to delete E2B snapshot %s, attempt %d', name, attempt)


@contextlib.contextmanager
def _ctrl_c_ends_it() -> Iterator[None]:
    """In the block, a Ctrl-C ends Python at once: E2B's client would hold it back until its request
    ends. A program that ignores a Ctrl-C goes on doing so."""
    before, changed = signal.getsignal(signal.SIGINT), False
    if before not in (None, signal.SIG_IGN):
        with contextlib.suppress(ValueError):  # only Python's main thread may
            signal.signal(signal.SIGINT, signal.SIG_DFL)
            changed = True
    try:
        yield
    finally:
        if changed:
            signal.signal(signal.SIGINT, before)


@atexit.register
def _delete_the_rest() -> None:
    """Delete what E2B still has of this process's, if it asked for something."""
    if (process := _process()) in _asked:
        with _ctrl_c_ends_it():
            _delete_what_is_left(process)


def _delete_what_is_left(process: str) -> None:
    """Delete the sandboxes of *process* but the held ones, then the snapshots, which E2B refuses
    while a sandbox runs from one."""
    until, listed = time.monotonic() + _END_S, []
    # A daemon thread goes on while this waits. What it gets then, nobody holds.
    kept = frozenset(held)
    while (wait := min(until, _asked[process] + _LISTED_S) - time.monotonic()) > 0:
        time.sleep(wait)
    try:
        pages = E2BClient.list(query=SandboxQuery(metadata={LABEL: process}))
        while pages.has_next and (left := until - time.monotonic()) > 0:
            listed += pages.next_items(request_timeout=left)
    except Exception as exc:
        said = error_text(exc)
        logger.warning('E2B did not say which sandboxes it still has of this process: %s', said)
    labels = {box.sandbox_id: box.metadata or {} for box in listed}
    boxes = [
        (E2BClient.kill, box)
        for box, its in labels.items()
        if its.get(LABEL) == process and its.get(NAME) in _names and box not in kept
    ]
    snapshots = [(E2BClient.delete_snapshot, name) for name in sorted(_snapshots)]
    for delete, name in [*boxes, *snapshots]:
        try:
            if (left := until - time.monotonic()) <= 0:
                raise TimeoutError(f'{_END_S} s were over')
            delete(name, request_timeout=left)
        except Exception as exc:
            said = error_text(exc)
            logger.warning('E2B may still have %s, which could not be deleted: %s', name, said)
