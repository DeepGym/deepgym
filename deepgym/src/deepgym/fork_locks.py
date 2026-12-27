"""A lock for a whole module, in a program that may fork."""

from __future__ import annotations

import os
import threading


def lock_over_forks() -> threading.RLock:
    """A lock for whose turn a fork waits as well. Otherwise its child could find the lock held by a
    thread that it does not have, and wait forever. A signal handler may fork while its own thread
    has the lock, so that may take it twice."""
    lock = threading.RLock()
    if hasattr(os, 'register_at_fork'):  # not on Windows
        os.register_at_fork(
            before=lock.acquire, after_in_parent=lock.release, after_in_child=lock.release
        )
    return lock
