"""Find the programs and packages of an image that the agent's account can't find.

Installers for a single user put programs into root's home, which most images close to others. The
agent then gets "command not found" for a program that the image has. Others it can start, but some
look for their packages in the home of who runs them. The image has these in root's home too, and an
agent without a network can't get them again. The result of a run says so, since nothing else in it
does.

Root runs it in the sandbox with ``python3 -I -S -c <this file's source> UID GID PATH``, and then
``NAME=VALUE`` for each of :data:`NAMES` that the image sets; stdlib only, so any image's Python
runs it. It prints what :func:`remark` reads, or nothing.
"""

from __future__ import annotations

import json
import os
import stat
import sys
from itertools import product
from os.path import dirname, isdir, isfile, join
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Mapping, Sequence

REMARK = "The image has programs or packages in folders where the agent can't find them: "
_MAX_LINKS = 40
# Programs that keep packages in the home of who runs them. By the variable that can name another
# place: the program, the place in a home, and the folders of which one is there if it has some.
_PACKAGES = {
    'RUSTUP_HOME': ('cargo', '.rustup', ('toolchains',)),
    'CARGO_HOME': ('cargo', '.cargo', ('registry/cache', 'git/db')),
    'GOMODCACHE': ('go', 'go/pkg/mod', ('cache/download',)),
    'COREPACK_HOME': ('corepack', '.cache/node/corepack', ('.',)),
}
NAMES = ('HOME', 'GOPATH', *_PACKAGES)
"""The variables that say where such a program has them when root runs it."""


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


def _packages_out_of_reach(
    uid: int, gid: int, on_path: Collection[str], homes: Sequence[str], env: Mapping[str, str]
) -> Iterator[tuple[str, str, list[str]]]:
    """Where a program that is *on_path* has packages that it doesn't find when the account runs it:
    the variable for the place, the place, and the folders on the way that are closed to the
    account. The place is the one that *env* sets, or else in the first of *homes* that has some."""
    for variable, (program, there, folders) in _PACKAGES.items():
        if program not in on_path:
            continue
        places = [env[variable]] if variable in env else [join(home, there) for home in homes]
        for place, folder in product(places, folders):
            way, real = _way(join(place, folder))
            if isdir(real) and _lets_in(real, uid, gid):
                shut = [above for above in way if not _lets_in(above, uid, gid)]
                if shut or variable not in env:
                    yield variable, place, shut
                break


def out_of_reach(
    uid: int, gid: int, path: str, **env: str
) -> dict[str, list[str] | dict[str, str]]:
    """What the account can't find in an image with this *path* that sets *env* of :data:`NAMES`:
    the ``folders`` with such programs and packages, those on the way that are ``closed`` to it, and
    for the packages the place of each variable that it ``needs`` and the image doesn't set. What
    is not for others at all doesn't count."""
    programs: dict[str, None] = {}
    closed: dict[str, None] = {}
    on_path: set[str] = set()
    listed_folders = [*filter(os.path.isabs, path.split(':'))]
    for listed in listed_folders:
        way, folder = _way(listed)
        if not isdir(folder):
            continue
        shut = [above for above in [*way, folder] if not _lets_in(above, uid, gid)]
        names = sorted(os.listdir(folder))
        on_path.update(names)
        for name in names:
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
    if 'GOPATH' in env:
        env.setdefault('GOMODCACHE', join(env['GOPATH'].split(':')[0], 'pkg/mod'))
    # The homes that PATH leads into, such as /root of /root/.cargo/bin, then root's.
    homes = [dirname(dirname(at)) for at in (*listed_folders, *programs)]
    homes.append(env.get('HOME', '/root'))
    folders = [*programs]
    needs: dict[str, str] = {}
    for variable, place, shut in _packages_out_of_reach(uid, gid, on_path, homes, env):
        folders.append(place)
        closed.update(dict.fromkeys(shut))
        if variable not in env:
            needs[variable] = place
    return {'folders': folders, 'closed': [*closed], 'needs': needs} if folders else {}


def remark(said: str) -> str:
    """The line for the result on what :func:`out_of_reach` found, printed as *said*, with what the
    Dockerfile lacks. With the way open the agent can start the programs. Their packages they find
    only with the variable, since they look for them in the agent's own home."""
    import shlex  # not needed where out_of_reach runs

    found = json.loads(said)
    lines, then = [], ''
    if found['closed']:
        lines.append(f'`RUN chmod o+x {shlex.join(found["closed"])}`')
        opened = ', '.join(found['closed'])
        then = f' The agent can then also open other files in {opened} whose mode allows it.'
    if found['needs']:
        places = (f'{name}={shlex.quote(place)}' for name, place in found['needs'].items())
        lines.append(f'`ENV {" ".join(places)}`')
    line = (
        f'{REMARK}{", ".join(found["folders"])}. If the task needs them, add '
        f"{' and '.join(lines)} to the image's Dockerfile.{then}"
    )
    # A name in the image can be no UTF-8, and a result that holds one could not be stored.
    return line.encode('utf-8', 'replace').decode('utf-8')


if __name__ == '__main__':
    env = dict(word.split('=', 1) for word in sys.argv[4:])
    found = out_of_reach(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], **env)
    if found:
        print(json.dumps(found))
