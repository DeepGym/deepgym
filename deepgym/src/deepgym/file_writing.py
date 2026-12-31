"""Write a file whole or not at all, and lock what several processes change: registries, QA
reports, approvals and build records."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def write_atomically(
    path: Path, text: str, *, exclusive: bool = False, mode: int | None = None
) -> None:
    """Write *text* to *path* so readers see the old file or the whole new one, never half.

    The text goes to a temporary file in the same directory, flushed to disk, then
    takes *path*'s place in one step. With *exclusive*, an existing *path* is never
    replaced. The file has *mode*, or without one is its owner's alone.

    Raises:
        FileExistsError: If *exclusive* and *path* already exists.
    """
    handle = tempfile.NamedTemporaryFile(
        'w', dir=path.parent, prefix=f'.{path.name}.', delete=False, encoding='utf-8'
    )
    temporary = Path(handle.name)
    try:
        with handle:  # on a full disk, closing it fails as the write did
            if mode is not None:
                temporary.chmod(mode)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        if exclusive:
            os.link(temporary, path)  # fails if path exists, and is atomic when it doesn't
        else:
            os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def take_lock(fd: int, *, wait: bool = True) -> None:
    """Lock the open file or folder *fd*, waiting while another process has it. The lock ends when
    *fd* is closed, or with this process, however it ends. On Windows nothing is locked.

    Raises:
        BlockingIOError: If another process has it and this one does not *wait*.
    """
    if os.name == 'posix':
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
