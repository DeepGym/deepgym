"""What E2B still has of this process's when Python ends: a sandbox whose creation or deletion got
no answer, one that E2B's client asked for twice, and a snapshot that could not be deleted."""

from __future__ import annotations

import atexit
import contextlib
import logging
import os
import signal
import time
from uuid import uuid4

from e2b import Sandbox as E2BClient
from e2b import SandboxQuery

logger = logging.getLogger(__name__)

LABEL = 'deepgym_process'
# How long all of that may take.
_END_S = 15
# E2B lists a new sandbox this long after the request for it at the latest.
_LISTED_S = 2
_BORN = uuid4().hex

# When each process here last asked for a sandbox, by its label. A forked one has its own.
_asked: dict[str, float] = {}
# The sandboxes that a caller holds open, by id.
held: set[str] = set()
# The snapshots whose deletion failed, or was interrupted, by name.
_snapshots: set[str] = set()


def _process() -> str:
    return f'{_BORN}-{os.getpid()}'


def asked() -> dict[str, str]:
    """Note that this process asks for a sandbox, and return the label that it needs."""
    _asked[_process()] = time.monotonic()
    return {LABEL: _process()}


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


@atexit.register
def _delete_the_rest() -> None:
    """Delete this process's sandboxes but the held ones, then the snapshots, which E2B refuses
    while a sandbox runs from one."""
    process = _process()
    if process not in _asked:
        return
    # E2B's client would hold a Ctrl-C back until its request ends.
    with contextlib.suppress(ValueError):
        signal.signal(signal.SIGINT, signal.SIG_DFL)
    until, listed = time.monotonic() + _END_S, []
    time.sleep(max(0.0, _asked[process] + _LISTED_S - time.monotonic()))
    try:
        query, left = SandboxQuery(metadata={LABEL: process}), until - time.monotonic()
        pages = E2BClient.list(query=query, request_timeout=left)
        while pages.has_next and time.monotonic() < until:
            listed += pages.next_items()
    except Exception as exc:
        logger.warning('E2B did not say which sandboxes it still has of this process: %s', exc)
    ours = [box.sandbox_id for box in listed if (box.metadata or {}).get(LABEL) == process]
    boxes = [(E2BClient.kill, box) for box in ours if box not in held]
    snapshots = [(E2BClient.delete_snapshot, name) for name in sorted(_snapshots)]
    for delete, name in [*boxes, *snapshots]:
        try:
            if (left := until - time.monotonic()) <= 0:
                raise TimeoutError(f'{_END_S} s were over')
            delete(name, request_timeout=left)
        except Exception as exc:
            logger.warning('E2B may still have %s, which could not be deleted: %s', name, exc)
