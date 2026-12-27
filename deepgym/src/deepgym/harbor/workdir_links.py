"""Refuse links in the work directory, or in Harbor's folder for outputs, that the tests could
follow to what they must not read.

A Harbor grader runs this standalone in the sandbox as root (``python3 -I -S -c SOURCE
FOLDER WORKDIR [GRADER_FOLDER ...]``), stdlib only, once root owns FOLDER and no process
of a non-root agent runs, so no link changes before the tests run. The tests run as root and
follow what they read through FOLDER, so it checks every link there and, where a link leads
to a folder, every link in that folder too. FOLDER is WORKDIR itself or, once that is checked,
the folder for outputs, whose links may lead into WORKDIR too. A link the other way is refused:
the folder for outputs is in a grader folder, and the tests write there.

Each link is followed a step at a time, folder links on its way included. It is refused when
a step enters /proc or /dev, where a path names something else for each process; lands in a
grader folder or a shared temp folder, where the grader and the tests write; or lands outside
both past a missing part (the lookup goes on past it, as a resolver that reads on would).
So is a loop, a chain of more links than the kernel follows, and a link with more than one
name, whose other name may sit anywhere. A step of a link in a system folder may pass a
missing part: only root writes there, so that link and its target are the image's. A link to
a folder outside both must lead into a system folder: a path the tests take on from it goes
on from where that folder really is, and only root writes there and in the folders above it.
Links to files may also lead anywhere else, such as a home folder or /opt. Exits 1 with the
reason when a link is refused or an entry can't be checked.
"""

from __future__ import annotations

import errno
import os
import stat
import sys
from collections.abc import Sequence

ROOT = '/'
PER_PROCESS = ('/proc', '/dev')
SHARED_TEMP = ('/tmp', '/var/tmp')  # /dev/shm is in /dev
SYSTEM = ('/usr', '/bin', '/sbin', '/lib', '/lib32', '/lib64', '/libx32', '/etc')
MAX_LINKS = 40  # Linux's MAXSYMLINKS: one lookup follows at most 40 links
_END = '\0'  # on the lookup stack, the end of a link's target (no path part holds a NUL)


def refused(checked: str, workdir: str, graders: Sequence[str]) -> list[str]:
    """Why each refused link in *checked* is refused, sorted; empty when the tests may follow
    them all.

    Raises:
        OSError: If a folder, an entry or a step on a link's way can't be looked at.
    """
    denied = tuple(_at_root(folder) for folder in (*graders, *SHARED_TEMP))
    system = tuple(_at_root(folder) for folder in SYSTEM)
    # The agent's own places. The tests write to a work directory in a shared temp folder, too.
    own = (checked,) if _inside(workdir, *denied) else (checked, workdir)
    reasons: list[str] = []
    walked: set[tuple[int, int]] = set()
    folders = [(checked, '')]  # still to walk, each with the link in *checked* leading there
    while folders:
        folder, via = folders.pop()
        for entry in _entries(folder, walked):
            if entry.is_dir(follow_symlinks=False):
                folders.append((entry.path, via))
            elif entry.is_symlink():
                why, onward = _check(entry, own, denied, system)
                if why:
                    reasons.append(f'{why}, reached through {via}' if via else why)
                elif onward:
                    folders.append((onward, via or entry.path))
    return sorted(reasons)


def _entries(folder: str, walked: set[tuple[int, int]]) -> list[os.DirEntry[str]]:
    """What *folder* holds, or nothing if it was walked already (or removed since found)."""
    try:
        found = os.stat(folder)
        if (found.st_dev, found.st_ino) in walked:
            return []
        walked.add((found.st_dev, found.st_ino))
        with os.scandir(folder) as listed:
            return list(listed)
    except (FileNotFoundError, NotADirectoryError):
        return []


def _check(
    entry: os.DirEntry[str], own: tuple[str, ...], denied: tuple[str, ...], system: tuple[str, ...]
) -> tuple[str, str]:
    """Why the tests must not follow *entry* ('' when they may), and the folder outside
    *own* it leads to, which the walk goes on into ('' when there is none)."""
    names = entry.stat(follow_symlinks=False).st_nlink
    if names > 1:
        return f'{entry.path} has {names} names', ''
    why, landing = _lookup(entry.path, own, denied, system)
    if why or _inside(landing, *own) or not os.path.isdir(landing):
        return why, ''
    if _inside(landing, *system):
        return '', landing
    outside = 'outside the work directory and the system folders'
    return f'{entry.path} leads to the folder {landing}, {outside}', ''


def _lookup(
    link: str, own: tuple[str, ...], denied: tuple[str, ...], system: tuple[str, ...]
) -> tuple[str, str]:
    """Why the tests must not follow *link* ('' when every step lands somewhere allowed), and
    where it leads: a path with no link in it, which need not exist.

    Raises:
        OSError: If a step can't be looked at for a reason other than a missing part.
    """
    todo: list[str] = []  # parts of link targets still to look up, the next one last
    missed: list[bool] = []  # per link being followed: whether its way passed a missing part
    image: list[bool] = []  # per link being followed: whether it sits in a system folder
    seen: set[tuple[str, tuple[str, ...]]] = set()  # lookup states: one seen twice loops
    here, followed = ROOT, 0

    def follow(path: str) -> str:
        nonlocal here, followed
        state = (path, tuple(todo))
        if state in seen:
            return f'{link} is part of a loop'
        followed += 1
        if followed > MAX_LINKS:
            return f'{link} goes through more than {MAX_LINKS} links'
        seen.add(state)
        target = os.readlink(path)
        missed.append(False)
        image.append(_inside(path, *system))
        todo.extend((_END, *reversed(target.split('/'))))
        here = ROOT if target.startswith('/') else os.path.dirname(path)
        return ''

    why = follow(link)
    while todo and not why:
        part = todo.pop()
        if part == _END:
            why = _landing(link, here, missed.pop(), image.pop(), own, denied)
        elif part in ('', '.', '..'):
            if not os.path.isdir(here):  # the kernel stops at a part that isn't a folder
                missed[:] = [True] * len(missed)
            if part == '..' and here != ROOT:
                here = os.path.dirname(here)
        else:
            path = os.path.join(here, part)
            entered = [place for place in PER_PROCESS if _inside(path, _at_root(place))]
            if entered:
                return f'{link} leads into {entered[0]}', path
            try:
                mode = os.lstat(path).st_mode
            except OSError as exc:
                if exc.errno not in (errno.ENOENT, errno.ENOTDIR):
                    raise
                missed[:] = [True] * len(missed)
                mode = 0
            if not stat.S_ISLNK(mode):
                here = path
                continue
            if todo[-1] == _END:  # the last part of a target: that link's step lands here
                todo.pop()
                why = _landing(link, path, missed.pop(), image.pop(), own, denied)
            why = why or follow(path)
    return why, here


def _landing(
    link: str,
    where: str,
    missed: bool,
    image: bool,
    own: tuple[str, ...],
    denied: tuple[str, ...],
) -> str:
    """Why a step of *link*'s lookup may not land at *where*, or ''. *missed*: the step passed
    a missing part; *image*: the link taking it sits in a system folder."""
    if _inside(where, *own):
        return ''
    for folder in denied:
        if _inside(where, folder):
            return f'{link} leads into {folder}'
    if missed and not image:
        return f'{link} leads to {where}, part of which does not exist'
    return ''


def _inside(path: str, *folders: str) -> bool:
    return any(os.path.commonpath((path, folder)) == folder for folder in folders)


def _at_root(path: str) -> str:
    return os.path.join(ROOT, path.lstrip('/'))


if __name__ == '__main__':
    checked, workdir, *graders = sys.argv[1:]
    try:
        reasons = refused(checked, workdir, graders)
    except OSError as exc:
        sys.exit(f'Could not check the links the tests could follow: {exc}')
    if reasons:
        sys.exit(
            f'Refusing {len(reasons)} link(s) the tests could follow from {checked}, '
            f'such as {reasons[0]}'
        )
