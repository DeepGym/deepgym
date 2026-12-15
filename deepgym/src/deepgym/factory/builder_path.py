"""The programs a build agent's shell finds: launchers in the build's folder, never the host's PATH.

The host's PATH holds the user's own tools (``~/.local/bin`` holds ``claude`` itself), so a
build's PATH is one folder of launchers for what a build runs, then the system's folders.
"""

import os
import shlex
import shutil
import sys
import sysconfig
from pathlib import Path

from deepgym.judge import sandbox_python

SYSTEM = ('/usr/bin', '/bin', '/usr/sbin', '/sbin')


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
        path.write_text(f'#!/bin/bash\nexec {shlex.join(command)} "$@"\n', encoding='utf-8')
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
            f'{name} is on your PATH only in your home folder itself, as {alone}, and a build '
            f'reads nothing of your home folder itself. Put {name} in a folder of its own on '
            'PATH.'
        )
    return None


def _env_program(cli: Path) -> str | None:
    """The program a script's ``#!/usr/bin/env`` line looks up on PATH, as Codex's npm
    launcher names node; None for a binary or a script that names its program by path."""
    try:
        with cli.open('rb') as file:
            if file.read(2) != b'#!':
                return None
            words = file.readline().decode(errors='replace').split()
    except OSError:
        return None
    if not words or Path(words[0]).name != 'env':
        return None
    named = [word for word in words[1:] if not word.startswith('-')]
    return named[0] if named else None
