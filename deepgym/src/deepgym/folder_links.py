"""Refuse a folder's file that is a link leading outside the folder.

A gym's files and a Harbor task's files are read by name as the folder's own, and go into
a sandbox, a prompt or an export: a link to a host file would carry that file along.
"""

from __future__ import annotations

import os
from pathlib import Path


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
