"""Find what lies on a machine and is as long as one of certain files. Runs inside the sandbox, as
root, with the standard library alone (see :mod:`deepgym.factory.second_ai_harbor`).

It looks into every folder, and into every git repository, whose history still holds a file that was
deleted. It prints a JSON object: a pair for each file (its SHA-256 and its path) and for each blob
(its git id and the repository), and the repositories that git could not read.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
from collections.abc import Iterator

_NO_DISK = {'/proc', '/sys'}


def search(root: str, sizes: set[int]) -> dict[str, list]:
    """What there is below *root* that is as long as one of *sizes*."""
    found: dict[str, list] = {'files': [], 'blobs': [], 'unread': []}
    for folder, folders, names in os.walk(root):
        folders[:] = [name for name in folders if os.path.join(folder, name) not in _NO_DISK]
        for path in (os.path.join(folder, name) for name in names):
            digest = _digest(path, sizes)
            if digest:
                found['files'].append((digest, path))
        if 'HEAD' in names and 'objects' in folders:
            try:
                found['blobs'] += [(blob, folder) for blob in _blobs(folder, sizes)]
            except (OSError, subprocess.CalledProcessError):
                found['unread'].append(folder)
    return found


def _digest(path: str, sizes: set[int]) -> str:
    """The SHA-256 of the file *path*. Nothing if it is a link, has another size or went away."""
    try:
        status = os.lstat(path)
        if not stat.S_ISREG(status.st_mode) or status.st_size not in sizes:
            return ''
        with open(path, 'rb') as file:
            return hashlib.sha256(file.read()).hexdigest()
    except FileNotFoundError:
        return ''


def _blobs(repository: str, sizes: set[int]) -> Iterator[str]:
    """The ids of all files that *repository* holds, also of those that are in no commit now."""
    git = ['git', '-c', 'safe.directory=*', f'--git-dir={repository}', 'cat-file']
    form = '--batch-check=%(objecttype) %(objectsize) %(objectname)'
    listed = subprocess.run(
        [*git, '--batch-all-objects', form], check=True, capture_output=True, text=True
    )
    for line in listed.stdout.splitlines():
        kind, size, name = line.split()
        if kind == 'blob' and int(size) in sizes:
            yield name


if __name__ == '__main__':
    print(json.dumps(search(sys.argv[1], set(map(int, sys.argv[2:])))))
