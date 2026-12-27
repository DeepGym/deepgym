"""What an answer may read in local mode: what programs need to run, and nothing that lies beside
it. The files of its own environment are hidden even there."""

from __future__ import annotations

import contextlib
import functools
import glob
import os
import re
import shutil
import subprocess
import sys
import sysconfig
from collections.abc import Collection, Iterable, Iterator, Sequence
from pathlib import Path

from deepgym.exceptions import SandboxError

_PARTS = ('bin', 'etc', 'include', 'lib', 'lib32', 'lib64', 'libexec', 'libx32', 'sbin', 'share')
"""What a folder of installed programs consists of. It can hold more, as /usr/src/app holds the
project in many a container, so the folder is never shown as a whole."""

_PYTHON_PARTS = (*_PARTS, 'ssl', 'openssl', 'readline', 'Python', 'Resources')
"""The same for an installed Python: conda's certificates, the two libraries that pyenv builds
beside it, and the library and the program of a framework on macOS. In the folder of a virtual
environment these names are not its own."""

_LOCAL = '/usr/local'
"""Where people install programs for every user of a machine."""

_MANY = 100
"""More environments than this are hidden with the folder that they lie in: each hidden folder takes
time, and bwrap takes no more than 9,000 arguments."""


def _parts(folder: str, *more: str) -> list[str]:
    return [f'{folder}/{name}' for name in (*_PARTS, *more)]


# The operating system and the software trees a Python links against (Homebrew's, MacPorts',
# Nix's, Apple's developer tools). Nothing else is readable, so nothing a user or another
# process wrote is: home, temp directories (other runs and their verifiers), mounted
# volumes, daemon sockets in /run and /var/run.
_SYSTEM = {
    'macos': (
        '/System',
        *_parts('/usr'),
        *_parts('/usr/local', 'Cellar', 'Frameworks', 'opt'),
        '/bin',
        '/sbin',
        '/dev',
        '/private/etc',
        '/private/var/db/timezone',
        '/private/var/select',
        '/private/var/db/xcode_select_link',
        '/Library/Frameworks',
        '/Library/Developer/CommandLineTools',
        '/Applications/Xcode.app/Contents/Developer',
        *_parts('/opt/homebrew', 'Cellar', 'Frameworks', 'opt'),
        *_parts('/opt/local', 'Library'),
        '/nix/store',
    ),
    'bwrap': (
        *_parts('/usr'),
        *_parts('/usr/local'),
        '/bin',
        '/sbin',
        '/lib',
        '/lib32',
        '/lib64',
        '/libx32',
        '/etc',
        '/sys',
        '/nix/store',
        '/gnu/store',
    ),
}


def system_trees(kind: str) -> list[str]:
    """The parts of the system that the sandbox *kind* shows, as far as they are there. A link is
    named as it is, since bwrap makes a linked tree (/bin -> usr/bin) again as the link."""
    found = [path for path in _SYSTEM[kind] if os.path.lexists(path)]
    if kind == 'macos':
        return found
    more = {os.path.realpath(folder): None for folder in loader_folders()}
    trees = {os.path.realpath(path) for path in found}
    return found + [folder for folder in more if not any(below(folder, tree) for tree in trees)]


@functools.cache
def loader_folders() -> tuple[str, ...]:
    """The folders below /usr from which programs load libraries, as ldconfig was told. A driver of
    a graphics card keeps them in a folder of its own, such as /usr/local/cuda/lib64."""
    try:
        listed = subprocess.run(['/sbin/ldconfig', '-p'], capture_output=True, timeout=10)
    except (OSError, subprocess.SubprocessError):  # Alpine has no such list.
        return ()
    libraries = re.findall(r' => (/.*)', os.fsdecode(listed.stdout))
    folders = dict.fromkeys(map(os.path.dirname, libraries))
    return tuple(folder for folder in folders if below(os.path.realpath(folder), '/usr'))


def linked_programs(shown: Sequence[str], own: Sequence[str]) -> dict[str, str]:
    """The links in /usr/local/bin and sbin that lead to a program elsewhere below /usr/local, each
    with the folder there that holds all of it: /usr/local/go for /usr/local/bin/go. In src, where
    projects lie as well, that is the folder of the program alone. A folder that lies in something
    *shown* is left out. So is one that is somebody's own: with one of the folders *own*, the home
    folder, this Python, or the script or the folder that DeepGym was started from."""
    places = [sys.prefix, os.path.expanduser('~'), *sys.path[:1]]
    with contextlib.suppress(OSError):  # one that is gone by now
        places.append(os.getcwd())
    private = [*own, *map(os.path.realpath, places)]
    found: dict[str, str] = {}
    top = os.path.realpath(_LOCAL)
    links = glob.glob(f'{_LOCAL}/bin/*') + glob.glob(f'{_LOCAL}/sbin/*')
    for link in filter(shutil.which, filter(os.path.islink, links)):
        names = os.path.relpath(os.path.realpath(link), top).split('/')
        folder = '/'.join([_LOCAL, *names[: 2 if names[0] == 'src' else 1]])
        if names[0] != '..' and not any(below(p, os.path.realpath(folder)) for p in private):
            found[link] = folder
    return {link: f for link, f in found.items() if not any(below(f, tree) for tree in shown)}


def python_trees(shown: Sequence[str]) -> list[str]:
    """Where this Python and its packages are, by the parts that it needs: somebody may have made
    the environment, or installed Python, in a folder that holds more. What lies in something that
    is *shown* anyway is left out, as bwrap before 0.9 makes no link where one is."""
    prefixes = {os.path.realpath(p) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix)}
    parts: list[str] = []
    for prefix in sorted(prefixes):
        if not os.path.isfile(f'{prefix}/pyvenv.cfg'):
            parts += [f'{prefix}/{name}' for name in _PYTHON_PARTS]
        else:
            parts += _parts(prefix, 'pyvenv.cfg')
            # Here `pip install -e git+https://...` keeps the package that it installs.
            checkouts = glob.glob(f'{glob.escape(prefix)}/src/*/.git/')
            parts += [checkout.removesuffix('/.git/') for checkout in checkouts]
    beside = [part for part in parts if not any(below(part, tree) for tree in shown)]
    return [part for part in beside if os.path.lexists(part)]


def out_of_sight(own: Sequence[str], shown: Sequence[str]) -> list[str]:
    """What the sandbox has to hide after all that it shows, so that no answer reads the folders
    *own*, each a real path with files of the environment itself. The first of them come last, so
    nothing that is done for others can bring them back.

    Raises:
        SandboxError: If one of *own* holds something that an answer needs to run.
    """
    real = {tree: os.path.realpath(tree) for tree in shown}
    hidden: dict[str, None] = {}
    for folder in reversed(own):
        around = [tree for tree in shown if below(folder, real[tree])]
        if around and (held := _needed_in(folder, real.values())):
            raise SandboxError(
                f'The folder of this environment, {folder}, holds what an answer needs to run '
                f'({held}). An answer could read its own verifier there, so nothing is graded. '
                'Give the environment a folder of its own.'
            )
        for place in (*_neighbours(folder, real.values()), folder) if around else ():
            for tree in around:
                # A tree can be shown by another path than its own, as /nix/store is if /nix is a
                # link.
                path = place if os.path.islink(tree) else tree + place[len(real[tree]) :]
                hidden.pop(path, None)
                hidden[path] = None
    return [*hidden]


def _neighbours(folder: str, trees: Collection[str]) -> list[str]:
    """The environments beside *folder*: the code of a later one can have the fix that this one asks
    for. If they are many, the folder around them, unless an answer needs it."""
    around, others = os.path.dirname(folder), []
    with contextlib.suppress(OSError):  # one that this user may not list
        for entry in os.scandir(around):
            needed = (f'{entry.path}/{name}' for name in ('verifier.py', 'task.md'))
            if entry.is_dir(follow_symlinks=False) and all(map(os.path.isfile, needed)):
                others.append(entry.path)
    return others if len(others) <= _MANY or _needed_in(around, trees) else [around]


def kept_by_repositories(folder: str) -> Iterator[str]:
    """Where the repositories around *folder* keep earlier versions of the files in it, and where
    their other working folders have the same files once more. What is gone, or closed to this user
    and so to every answer, is left out."""
    for above in map(str, Path(folder).parents):
        for name in ('.git', '.hg', '.svn', '.jj'):
            history = f'{above}/{name}'
            if os.path.isfile(history):  # in a second working folder, and in a submodule
                history = os.path.join(above, _named_in(history).partition('gitdir:')[2].strip())
            if os.path.isdir(history) and history != os.path.join(above, ''):
                shared, inside = _shared(history), os.path.relpath(folder, above)
                others = [other for other in _working_folders(shared) if other != above]
                kept = [os.path.realpath(history), shared, *_objects_elsewhere(shared)]
                kept += [os.path.join(other, inside) for other in others]
                yield from filter(os.path.isdir, kept)


def _named_in(file: str) -> str:
    """The paths in one of Git's files, or nothing if it can't be read. A crash of the machine can
    leave zero bytes there, which no path may hold."""
    with contextlib.suppress(OSError), open(file, 'rb') as handle:
        return os.fsdecode(handle.read()).partition('\0')[0].strip()
    return ''


def _shared(history: str) -> str:
    """The folder that all working folders of a repository share, by the *history* of one."""
    return os.path.realpath(os.path.join(history, _named_in(f'{history}/commondir')))


def _objects_elsewhere(shared: str) -> list[str]:
    """Where another repository has objects for the one with the history *shared*."""
    named = _named_in(f'{shared}/objects/info/alternates').splitlines()
    return [os.path.realpath(os.path.join(shared, 'objects', path)) for path in named]


def _working_folders(shared: str) -> list[str]:
    """The working folders of the repository with the history *shared*."""
    first = [os.path.dirname(shared)] if os.path.basename(shared) == '.git' else []
    files = glob.glob(f'{glob.escape(shared)}/worktrees/*/gitdir')
    named = (os.path.join(os.path.dirname(file), _named_in(file)) for file in files)
    return first + [os.path.dirname(os.path.realpath(git)) for git in named]


def _needed_in(folder: str, trees: Iterable[str]) -> str | None:
    """What *folder* holds of the *trees* that are shown, or of what this Python imports from. The
    first folder of its path is that of the command, or the one where it was started."""
    imports = filter(os.path.isdir, [*sys.path[1:], sysconfig.get_path('stdlib')])
    needed = [*trees, *map(os.path.realpath, imports)]
    return next((path for path in needed if below(path, folder)), None)


def below(path: str, folder: str) -> bool:
    """Whether *path* is *folder* or lies in it, by their names alone. macOS takes a name in capital
    and in small letters for the same."""
    if sys.platform == 'darwin':
        path, folder = path.casefold(), folder.casefold()
    return path == folder or path.startswith(f'{folder}/')
