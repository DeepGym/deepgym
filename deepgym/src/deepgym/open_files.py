"""How many files the ``deepgym`` command may have open at once."""

from __future__ import annotations

import contextlib

_MOST = 10_240
"""macOS's OPEN_MAX: setrlimit(2) there says to ask for no more."""


def allow_many_open_files() -> None:
    """Raise this process's limit on open files to what the system lets it have, up to
    :data:`_MOST`: a Mac's terminal starts commands with 256, and each model call that a helper of
    an agent has open needs two. Where there is no such limit (Windows), or it may not be raised,
    things stay as they are."""
    with contextlib.suppress(ImportError, OSError, ValueError):
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        most = _MOST if hard == resource.RLIM_INFINITY else min(hard, _MOST)
        if soft != resource.RLIM_INFINITY and soft < most:
            resource.setrlimit(resource.RLIMIT_NOFILE, (most, hard))
