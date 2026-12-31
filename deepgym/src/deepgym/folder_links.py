"""The links on the way to a file, a path as its file system names it, and a folder's file that is
a link leading outside it.

A gym's files and a Harbor task's files are read by name as the folder's own, and go into
a sandbox, a prompt or an export: a link to a host file would carry that file along.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterable, Iterator
from pathlib import Path

# The most links Linux follows in one path (macOS follows 32): a link loop stops there.
_MAX_LINKS = 40
# The most bytes in a path that macOS names (PATH_MAX in its sys/syslimits.h).
_PATH_MAX = 1024


def links_to(path: Path) -> Iterator[Path]:
    """Each link met on the way to *path*, an absolute path, where it is met: in a folder whose
    own links are followed."""
    folder, parts, hops = Path(path.anchor), list(path.parts[1:]), 0
    while parts and hops < _MAX_LINKS:
        name = parts.pop(0)
        entry = folder / name
        if name == '..':
            folder = folder.parent
        elif entry.is_symlink():
            hops += 1
            yield entry
            target = Path(os.readlink(entry))
            folder = Path(target.anchor) if target.is_absolute() else folder
            parts[:0] = target.parts[1:] if target.is_absolute() else target.parts
        elif name != '.':
            folder = entry


def as_stored(path: Path) -> Path:
    """The absolute *path* as its file system names it. macOS finds a folder by its name in any
    letter case and Unicode form, so the paths of a folder and of a file in it can begin
    differently. A name that is no folder, a link too, stays as it is given, and so does the
    whole path where macOS names nothing on it."""
    if not hasattr(os, 'O_EVTONLY'):  # As on every system but macOS.
        return path
    import fcntl  # not on Windows

    for folder in (path, *path.parents):
        with contextlib.suppress(OSError):  # No folder, not there, or closed to this user.
            opened = os.open(folder, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_EVTONLY)
            try:
                named = fcntl.fcntl(opened, fcntl.F_GETPATH, bytes(_PATH_MAX))
            finally:
                os.close(opened)
            return Path(os.fsdecode(named.partition(b'\0')[0]), *path.parts[len(folder.parts) :])
    return path


def within(path: Path, folders: Iterable[Path]) -> bool:
    """Whether *path* is one of *folders* or in one, by their names."""
    return any(path.is_relative_to(folder) for folder in folders)


def refuse_link_outside(root: Path, rel: str) -> None:
    """Refuse the file *rel* of the folder *root* if it leads outside *root*.

    A link loop inside *root* is not refused here: it leads to no file, so reading it fails.
    The links are followed with ``os.path.realpath``: ``Path.resolve`` raises on a loop
    before Python 3.13.

    Raises:
        ValueError: Naming the file and the folder.
    """
    if not Path(os.path.realpath(root / rel)).is_relative_to(os.path.realpath(root)):
        raise ValueError(f'{rel} links outside {root.name}; copy the file in')
