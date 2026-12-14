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

SYSTEM = ('/usr/bin', '/bin', '/usr/sbin', '/sbin')


def search_path(folder: Path, binary: str) -> str:
    """Fill *folder* with launchers and return the agent's PATH: *folder*, then the system's.

    The launchers start this Python's ``deepgym``, the Python itself (as ``python`` and
    ``python3``), git and, when the CLI *binary* is a script such as Codex's npm launcher, the
    program its ``#!/usr/bin/env`` line names. The CLI itself starts by its full path. Each
    launcher runs its program by the program's own path: a link to a virtual environment's
    Python would start that Python outside the environment.
    """
    folder.mkdir(mode=0o700, exist_ok=True)
    for name, program in programs(binary).items():
        path = folder / name
        path.write_text(f'#!/bin/sh\nexec {shlex.quote(program)} "$@"\n', encoding='utf-8')
        path.chmod(0o700)
    return os.pathsep.join([str(folder), *SYSTEM])


def programs(binary: str) -> dict[str, str]:
    """The programs :func:`search_path`'s launchers start, by name, where each is found."""
    deepgym = Path(sysconfig.get_path('scripts'), 'deepgym')
    found = {
        'deepgym': str(deepgym) if deepgym.is_file() else shutil.which('deepgym'),
        'python': sys.executable,
        'python3': sys.executable,
        'git': shutil.which('git'),
    }
    if launcher := _env_program(Path(binary).resolve()):
        found[launcher] = shutil.which(launcher)
    return {name: program for name, program in found.items() if program}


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
