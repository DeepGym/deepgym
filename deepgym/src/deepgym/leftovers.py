"""Delete what an answer has left behind."""

from __future__ import annotations

import contextlib
import math
import os
import shutil
import subprocess
from pathlib import Path

_FEW_LEVELS = 10


def delete_folder(folder: str | Path) -> None:
    """Delete *folder* with all that is in it. What can't be deleted stays, without an error: it
    may be from an earlier answer, and a later one must not lose its verdict for that.

    Folders that go deep are left to ``rm``. :func:`shutil.rmtree` keeps a file open for each
    level, so that the answers beside it can't open theirs, and ends with a RecursionError in
    some versions of Python.
    """
    if _open_folders(folder):
        shutil.rmtree(folder, ignore_errors=True)
        return
    with contextlib.suppress(OSError):  # there is no rm, say
        subprocess.run(
            ['rm', '-rf', '--', folder], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )


def _open_folders(top: str | Path) -> bool:
    """Open each folder in *top*, as an answer may have closed some, and one that is closed can't
    be emptied. Return whether there are only a few levels of them.

    Files stay as they are: one may have a second name elsewhere (a hard link), which a folder
    can't have. No link is followed.
    """
    if os.path.islink(top) or not os.path.isdir(top):
        return False
    level, depth = [top], 0
    while level:
        inner = []
        for folder in level:
            try:
                os.chmod(folder, 0o700)
                inner += [e.path for e in os.scandir(folder) if e.is_dir(follow_symlinks=False)]
            except OSError:  # it isn't ours, or the path to it is too long: it may go deep
                depth = math.inf
        level, depth = inner, depth + 1
    return depth <= _FEW_LEVELS
