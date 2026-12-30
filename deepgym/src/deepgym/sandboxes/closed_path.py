"""Find the programs on the image's PATH that the agent's account can't reach.

Installers for a single user put programs into root's home, which most images close to others. The
agent then gets "command not found" for a program that the image has. The result of a run says so,
since nothing else in it does.

Root runs it in the sandbox with ``python3 -I -S -c <this file's source> UID GID PATH``; stdlib
only, so any image's Python runs it. It prints what :func:`remark` reads, or nothing.
"""

from __future__ import annotations

import json
import os
import stat
import sys
from os.path import dirname, isdir, isfile, join
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

REMARK = 'The PATH of the image leads to programs in folders that are closed to the agent: '
_MAX_LINKS = 40


def _way(path: str) -> tuple[list[str], str]:
    """Each folder that one has to enter on the way to absolute *path*, through every link, and
    where it really leads."""
    folders, here, links = [], '/', 0
    names = path.split('/')[::-1]
    while names:
        name = names.pop()
        if name in ('', '.'):
            continue
        folders.append(here)
        there = dirname(here) if name == '..' else join(here, name)
        if not os.path.islink(there):
            here = there
            continue
        links += 1
        if links > _MAX_LINKS:
            raise OSError(f'more than {_MAX_LINKS} links in {path}')
        target = os.readlink(there)
        here = '/' if target.startswith('/') else here
        names += target.split('/')[::-1]
    return folders, here


def _lets_in(path: str, uid: int, gid: int) -> bool:
    """Whether the account may enter the folder, or start the program, at *path*."""
    info = os.stat(path)
    if info.st_uid == uid:
        return bool(info.st_mode & stat.S_IXUSR)
    return bool(info.st_mode & (stat.S_IXGRP if info.st_gid == gid else stat.S_IXOTH))


def out_of_reach(uid: int, gid: int, path: str) -> dict[str, list[str]]:
    """The folders with programs that *path* leads to and the account can't enter, the folders on
    the way that are closed to it, and what rustup keeps beside its programs there. A program that
    is not for others at all doesn't count."""
    programs: dict[str, None] = {}
    closed: dict[str, None] = {}
    for listed in filter(os.path.isabs, path.split(':')):
        way, folder = _way(listed)
        if not isdir(folder):
            continue
        shut = [above for above in [*way, folder] if not _lets_in(above, uid, gid)]
        for name in sorted(os.listdir(folder)):
            entry = join(folder, name)
            if not shut and not os.path.islink(entry):
                continue
            try:
                led, program = _way(entry)
                if not isfile(program) or not _lets_in(program, uid, gid):
                    continue
                on_the_way = shut + [above for above in led if not _lets_in(above, uid, gid)]
            except OSError:
                continue
            if on_the_way:
                programs[listed if shut else dirname(program)] = None
                closed.update(dict.fromkeys(on_the_way))
    homes = [join(dirname(dirname(at)), '.rustup') for at in programs if isfile(join(at, 'rustup'))]
    found = {'programs': [*programs], 'closed': [*closed], 'rustup': [*filter(isdir, homes)]}
    return found if programs else {}


def remark(said: str, env: Mapping[str, str]) -> str:
    """The line for the result on what :func:`out_of_reach` found, printed as *said*, in an image
    that sets *env*. With the way open, uv, bun, node and what Go installed work. Those of rustup
    look for their toolchain in the home of who starts them, unless a variable names its place."""
    import shlex  # not needed where out_of_reach runs

    found = json.loads(said)
    line = (
        f'{REMARK}{", ".join(found["programs"])}. If the task needs them, open the way in the '
        'image with this line, after which the agent can also open other files there whose mode '
        f'allows it: RUN chmod o+x {shlex.join(found["closed"])}'
    )
    if found['rustup'] and 'RUSTUP_HOME' not in env:
        home = f'ENV RUSTUP_HOME={shlex.quote(found["rustup"][0])}'
        line += f'. What rustup installed, such as cargo, also needs {home}'
    # A name in the image can be no UTF-8, and a result that holds one could not be stored.
    return line.encode('utf-8', 'replace').decode('utf-8')


if __name__ == '__main__':
    found = out_of_reach(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
    if found:
        print(json.dumps(found))
