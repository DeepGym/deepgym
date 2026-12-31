"""The CLI a build starts, and the programs its agent's shell finds: launchers in the build's
folder, never the host's PATH.

The host's PATH holds the user's own tools (``~/.local/bin`` holds ``claude`` itself), so a
build's PATH is one folder of launchers for what a build runs, then the system's folders.
"""

import os
import re
import shlex
import shutil
import sys
import sysconfig
from pathlib import Path

from deepgym.judge import sandbox_python

SYSTEM = ('/usr/bin', '/bin', '/usr/sbin', '/sbin')
# Node looks for OpenSSL's settings at its start, and does not start where it may not look: on macOS
# in /System/Library/OpenSSL or, if it is Homebrew's, in the etc of its prefix (Node 18 to 26). So
# there it gets the system's own, unless a command names others.
_NODE_SETTINGS = 'OPENSSL_CONF="${OPENSSL_CONF:-/private/etc/ssl/openssl.cnf}" '
# How pnpm's own start script names its program: in a line of its own since pnpm 11, before that
# only in its command.
_PNPM = (
    re.compile(r'^# cmd-shim-target=(.+)$', re.MULTILINE),
    re.compile(
        r'^(?:  exec (?:node|"\$basedir/node") +)?"\$basedir/([^"\n]+)" +"\$@"$', re.MULTILINE
    ),
)


def cli_program(name: str, found: str) -> str:
    """The program of the CLI *name* that is *found* on the host's PATH, by its real path: its
    links followed, and each script in front of it that says what it starts (:func:`_behind`).

    A build starts that program itself. Codex starts itself again in its sandbox by the path it
    was started by, and on macOS that sandbox has no link (0.180.0). And what a script in front
    sets or adds does not reach a build: an option of it could open the sandbox. A script that
    does not say what it starts is returned itself, for the check before the start to refuse.
    """
    program, seen = Path(os.path.realpath(found)), set()
    while program not in seen and (behind := _behind(program, name)):
        seen.add(program)
        program = behind
    return str(program)


def is_script_in_front(cli: Path) -> bool:
    """Whether *cli* is a script that a person or a package manager put in front of a CLI: any
    but one in JavaScript, which is a CLI itself."""
    words = _first_line(cli)
    return bool(words) and Path(_env_program(cli) or words[0]).name != 'node'


def _behind(script: Path, name: str) -> Path | None:
    """The program of the CLI *name* that *script* starts, if *script* is pnpm's own or its last
    command is ``exec`` of an absolute path, as in a small one of a person's own. None for any
    other: what it starts would be a guess."""
    if not is_script_in_front(script):
        return None
    text = script.read_text(encoding='utf-8', errors='replace')
    if found := next(filter(None, (pattern.search(text) for pattern in _PNPM)), None):
        named = script.parent / found[1]
    else:
        lines = [line for line in text.splitlines() if line.strip() and line.lstrip()[0] != '#']
        try:
            command, *words = shlex.split(lines[-1])
        except (IndexError, ValueError):
            return None
        words = words[2:] if words[:1] == ['-a'] else words  # exec -a NAME, as Nix's scripts do.
        named = Path(words[0]) if command == 'exec' and words else Path()
    known = named.is_absolute() and name in named.name and shutil.which(named)
    return Path(os.path.realpath(named)) if known else None


def search_path(folder: Path, binary: str) -> str:
    """Fill *folder* with launchers and return the agent's PATH: *folder*, then the system's.

    The launchers start this Python (as ``python`` and ``python3``) and the :func:`programs`.
    The CLI itself starts by its full path. Each launcher starts a program's real file, its
    links followed, so a command passes no link on the way: Codex lets a command follow a
    link only in a folder it may read (0.177.1), and uv's Python is a link to its minor
    version's folder. A macOS framework build of Python is the one exception, see
    :func:`_python`. The ``deepgym`` script of this environment runs under this Python, never
    through the script's ``#!`` line.
    """
    folder.mkdir(mode=0o700, exist_ok=True)
    python = _python()
    own = _script()
    launchers = {'python': python, 'python3': python}
    for name, program in programs(binary).items():
        launchers[name] = [*python, program] if program == own else [program]
    for name, command in launchers.items():
        path = folder / name
        settings = _NODE_SETTINGS if name == 'node' and sys.platform == 'darwin' else ''
        line = f'{settings}exec {shlex.join(command)} "$@"'
        path.write_text(f'#!/bin/bash\n{line}\n', encoding='utf-8')
        path.chmod(0o700)
    return os.pathsep.join([str(folder), *SYSTEM])


def _python() -> list[str]:
    """How a launcher starts this Python: its real file under the name
    :func:`~deepgym.judge.sandbox_python` gives it (bash's ``exec -a``), its path in its
    virtual environment, which keeps the environment, else its real file. A macOS framework
    build, as Homebrew's and python.org's Pythons are, finds its environment by the path it
    starts by, never by that name, so it starts by the name, its links followed."""
    name = sandbox_python()
    if sysconfig.get_config_var('PYTHONFRAMEWORK'):
        return [name]
    return ['-a', name, os.path.realpath(sys.executable)]


def programs(binary: str) -> dict[str, str]:
    """The programs the launchers start besides this Python, by name, each at its real path:
    the ``deepgym`` script of this Python's environment, else the one on the host's PATH,
    git, and, when the CLI *binary* is a script such as Codex's npm launcher, the program its
    ``#!/usr/bin/env`` line names."""
    found = {'deepgym': _script() or _on_path('deepgym'), 'git': _on_path('git')}
    if launcher := _env_program(Path(binary).resolve()):
        found[launcher] = _on_path(launcher)
    return {name: program for name, program in found.items() if program}


def _script() -> str | None:
    """The real path of the ``deepgym`` script of this Python's environment, if it has one."""
    script = Path(sysconfig.get_path('scripts'), 'deepgym')
    return os.path.realpath(script) if script.is_file() else None


def _on_path(name: str) -> str | None:
    """Where *name* is on the host's PATH, its links followed, leaving out the home folder
    itself.

    Raises:
        ValueError: When *name* is on PATH there alone: a build reads nothing of the home
            folder itself.
    """
    home = os.path.realpath(Path.home())
    folders = os.environ.get('PATH', os.defpath).split(os.pathsep)
    kept = [folder for folder in folders if os.path.realpath(folder) != home]
    if found := shutil.which(name, path=os.pathsep.join(kept)):
        return os.path.realpath(found)
    if alone := shutil.which(name, path=os.pathsep.join(folders)):
        raise ValueError(
            f'{name} is on your PATH only in your home folder itself, as {alone}, and no agent '
            f'may read anything of your home folder itself. Put {name} in a folder of its own on '
            'PATH.'
        )
    return None


def _env_program(cli: Path) -> str | None:
    """The program a script's ``#!/usr/bin/env`` line looks up on PATH, as Codex's npm
    launcher names node; None for a binary or a script that names its program by path."""
    words = _first_line(cli)
    if not words or Path(words[0]).name != 'env':
        return None
    named = [word for word in words[1:] if not word.startswith('-')]
    return named[0] if named else None


def _first_line(cli: Path) -> list[str]:
    """The words of a script's ``#!`` line; none for a binary or a file that cannot be read."""
    try:
        with cli.open('rb') as file:
            return file.readline().decode(errors='replace').split() if file.read(2) == b'#!' else []
    except OSError:
        return []
