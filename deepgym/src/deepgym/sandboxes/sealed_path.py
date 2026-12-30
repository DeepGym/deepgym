"""Prove that only root can change what root runs through a PATH, from inside the sandbox.

Run as root with ``python3 -I -c <this file's source> folder...``; stdlib only, so any image's
Python runs it. Every folder, each folder above it, every entry in it, and every path a link
among them leads through must be owned by root and closed to group and other writes. An ACL
that lets anyone else write shows as group write, so it fails too. A link is followed, not
refused (``/bin`` links to ``usr/bin`` in most images): the folder holding it and everything
it leads through are checked. A missing folder passes, as only root can create one in a
folder that passed.

It prints :data:`SEALED` and exits 0, or prints why not and exits 1. Anything it can't check
(an entry it can't stat, a link loop, a folder that is a file) fails, never passes.

An image build runs it with ``--fix`` before the folders: each path that would fail is first
given to root where that is safe (see :func:`_give_to_root`), then checked the same way. The
setup of a session does that with ``--agent UID GID`` (see :func:`_give_to_root_beside`).
"""

from __future__ import annotations

import os
import stat
import sys
from os import listdir, lstat, readlink
from os.path import dirname, join, realpath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    Fix = Callable[[str, os.stat_result], None]

SEALED = 'sealed'
_MAX_LINKS = 40


class UnsealedError(Exception):
    """Someone besides root could change this path."""


def _changeable(info: os.stat_result) -> bool:
    """Whether anyone besides root can change what *info* describes. A link's own owner
    and mode don't matter, only its folder and target."""
    return not stat.S_ISLNK(info.st_mode) and bool(info.st_uid != 0 or info.st_mode & 0o022)


def _homes() -> set[str]:
    """The home folders of the image's accounts other than root, as they really are."""
    import pwd  # only what gives something to root reads accounts

    return {realpath(entry.pw_dir) for entry in pwd.getpwall() if entry.pw_uid != 0}


def _give_to_root(path: str, info: os.stat_result) -> None:
    """Make the file or folder at *path* root's and closed to group and other writes.

    A new owner never inherits setuid or setgid, so no program of another user's becomes
    root's. Three kinds are left as they are, as changing them would break what others
    rely on: a shared folder (sticky, as ``/tmp``), the home folder of another account, and
    anything but a file or folder (a device, say).

    Raises:
        UnsealedError: If *path* is one of those.
    """
    if not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
        raise UnsealedError(f'{path} is not a file or folder, so it is not given to root')
    if stat.S_ISDIR(info.st_mode) and info.st_mode & stat.S_ISVTX:
        raise UnsealedError(f'{path} is a shared folder, so it is not given to root')
    if path in _homes():
        raise UnsealedError(f'{path} is the home folder of another account')
    mode = stat.S_IMODE(info.st_mode) & ~0o022
    if info.st_uid != 0:
        os.lchown(path, 0, 0)  # an attribute, not imported: Windows has none
        mode &= ~(stat.S_ISUID | stat.S_ISGID)
    os.chmod(path, mode)


def _line(command: str, path: str) -> str:
    """The line of a Dockerfile that runs *command* on *path*."""
    import shlex

    return f'RUN {command} {shlex.quote(path)}'


def _groups(uid: int, gid: int) -> list[int]:
    """The account's own group *gid* and all others that list it."""
    import pwd

    try:
        return os.getgrouplist(pwd.getpwuid(uid).pw_name, gid)
    except KeyError:  # a number without an account
        return [gid]


def _give_to_root_beside(uid: int, gid: int) -> Fix:
    """What does that in a sandbox whose agent has the account *uid* and *gid*. What the agent may
    change stays as it is, as it may have to, and is refused. So are what another group than root's
    or everybody may write to, as the image may count on that, and what would no longer work: a
    program that starts with its owner's rights, and what others can't read or run, but its owner
    or its group can."""

    def give(path: str, info: os.stat_result) -> None:
        mode = info.st_mode
        if stat.S_ISREG(mode) and mode & (stat.S_ISUID | stat.S_ISGID):
            return
        writers = mode & 0o022
        if writers:
            if (info.st_uid, info.st_gid, writers) != (0, 0, 0o020):
                return
            if 0 in _groups(uid, gid):
                raise UnsealedError(
                    f"{path} can be changed by root's group, and the agent is in it. Close it in "
                    f'the image: {_line("chmod -R g-w", path)}'
                )
        elif info.st_uid == uid:
            raise UnsealedError(
                f'{path} belongs to the agent. If it is not in the work directory, give it to root '
                f'in the image: {_line("chown -R 0:0", path)}'
            )
        elif (mode >> 6 | mode >> 3) & ~mode & 0o5:
            return
        _give_to_root(path, info)

    return give


def _checked(path: str, fix: Fix | None = None) -> os.stat_result | None:
    """Return *path*'s own lstat, None if it doesn't exist; raise unless only root can
    change it, once *fix* has seen what would fail."""
    try:
        info = lstat(path)
    except FileNotFoundError:
        return None
    if fix and _changeable(info):
        fix(path, info)
        info = lstat(path)
    if _changeable(info):
        mode = stat.filemode(info.st_mode)
        raise UnsealedError(f'{path} is owned by uid {info.st_uid} with mode {mode}')
    return info


def resolve(path: str, links: int = 0, *, fix: Fix | None = None) -> str | None:
    """Return where absolute *path* really leads, or None if that doesn't exist, after
    checking ``/``, every component on the way, and every link's target the same way."""
    if links > _MAX_LINKS:
        raise UnsealedError(f'more than {_MAX_LINKS} links resolving {path}')
    _checked('/', fix)
    real, is_dir = '/', True
    for name in path.split('/'):
        if not is_dir:  # as the kernel: nothing, not even '.', '..' or '/', follows a file
            raise NotADirectoryError(f'{real} is not a folder, in {path}')
        if name in ('', '.'):
            continue
        if name == '..':
            real = dirname(real)
            continue
        here = join(real, name)
        info = _checked(here, fix)
        if info is None:
            return None
        if stat.S_ISLNK(info.st_mode):
            here = resolve(join(real, readlink(here)), links + 1, fix=fix)
            if here is None:
                return None
            info = lstat(here)
        real, is_dir = here, stat.S_ISDIR(info.st_mode)
    return real


def check(folders: list[str], *, fix: Fix | None = None) -> None:
    """Raise unless only root can change *folders*, what's in them and what leads to them.

    Args:
        folders: The folders, as on a PATH.
        fix: What first tries to mend each path that would fail (see the module).

    Raises:
        UnsealedError: If something besides root could change one of them.
        OSError: If a path can't be checked.
    """
    for folder in folders:
        real = resolve(folder, fix=fix)
        if real is not None:
            for name in sorted(listdir(real)):
                resolve(join(real, name), fix=fix)


if __name__ == '__main__':
    fix, folders = None, sys.argv[1:]
    if folders[:1] == ['--fix']:
        fix, folders = _give_to_root, folders[1:]
    elif folders[:1] == ['--agent']:
        fix, folders = _give_to_root_beside(int(folders[1]), int(folders[2])), folders[3:]
    try:
        check(folders, fix=fix)
    except (OSError, UnsealedError) as exc:
        print(f'root would run what others can change: {exc}')
        sys.exit(1)
    print(SEALED)
