"""Hash files, and compare what a folder held with what it holds."""

from __future__ import annotations

import hashlib
import unicodedata
from collections.abc import Mapping
from pathlib import Path


def file_sha256(path: Path) -> str:
    """The SHA-256 of the file at *path*, a megabyte at a time: a gym can hold a file that is larger
    than the memory."""
    digest = hashlib.sha256()
    with path.open('rb') as file:
        while part := file.read(1 << 20):
            digest.update(part)
    return digest.hexdigest()


def changes(then: Mapping[str, str], now: Mapping[str, str]) -> dict[str, list[str]]:
    """The names whose hash was ``changed``, and those that were ``added`` or ``removed``, from
    *then* to *now*. Git on a Mac can write an accented letter of a name in another way than the
    folder did, so a name that is gone and one that came are the same if only that differs. Linux
    can hold both of them side by side, as two files."""
    new = sorted(now.keys() - then.keys())
    came = {unicodedata.normalize('NFC', name): name for name in new}
    same = {name: name for name in then.keys() & now.keys()}
    for name in sorted(then.keys() - now.keys()):
        if other := came.pop(unicodedata.normalize('NFC', name), None):
            same[name] = other
    return {
        'changed': sorted(name for name, other in same.items() if then[name] != now[other]),
        'added': sorted(now.keys() - same.values()),
        # Not a folder: its files are named, and a clone has none that was empty.
        'removed': sorted(name for name in then.keys() - same.keys() if then[name] != 'directory'),
    }
