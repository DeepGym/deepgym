"""The links on the way to a file, and a folder's file that is a link leading outside it.

A gym's files and a Harbor task's files are read by name as the folder's own, and go into
a sandbox, a prompt or an export: a link to a host file would carry that file along.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

# The most links Linux follows in one path (macOS follows 32): a link loop stops there.
_MAX_LINKS = 40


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
