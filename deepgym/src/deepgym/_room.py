"""Print each folder whose file system has too little room left to start a program as root.

A session runs this standalone in the sandbox (``python3 -I -S -c``), stdlib only, when its
verifier could not be put in place or started::

    python3 -I -S -c SOURCE MIN_BYTES MIN_INODES FOLDER...

Root may use the blocks a file system keeps for it, so they count as free here. The floors
are the solution runtime's (``deepgym.solution_runtime.MIN_FREE_BYTES`` and
``MIN_FREE_INODES``). A file system that reports no inode counts at all has no inode limit.
A folder that can't be measured (it is missing, say) is skipped, so the others still count.
"""

from __future__ import annotations

import os
import sys


def short_of_room(folder: str, min_bytes: int, min_inodes: int) -> str | None:
    """What *folder*'s file system has left, if that is below a floor; None if it has room."""
    disk = os.statvfs(folder)
    free_bytes = disk.f_bfree * disk.f_frsize
    if free_bytes < min_bytes or (disk.f_files and disk.f_ffree < min_inodes):
        return f'{folder}: {free_bytes} bytes and {disk.f_ffree} inodes free'
    return None


if __name__ == '__main__':
    floor_bytes, floor_inodes, *folders = sys.argv[1:]
    for folder in folders:
        try:
            short = short_of_room(folder, int(floor_bytes), int(floor_inodes))
        except OSError:
            continue
        if short:
            print(short)
