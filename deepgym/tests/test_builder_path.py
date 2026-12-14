"""A build agent's PATH: launchers for what a build runs, in the build's folder, then the system."""

import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

from deepgym.factory.builder_path import SYSTEM, search_path
from deepgym.factory.builder_reads import unreadable_paths


def _program(folder: Path, name: str, text: str = '') -> Path:
    """An executable in *folder*; by default a script that prints its name and arguments."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(text or f'#!/bin/sh\necho {name} "$@"\n')
    path.chmod(0o755)
    return path


def _run(path: Path, *args: str) -> str:
    return subprocess.run([str(path), *args], capture_output=True, text=True, check=True).stdout


def _host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    """Put stand-ins for *names* first on the host's PATH, with another tool of the user's, in a
    folder whose name has a space, as macOS's Application Support has: a launcher quotes it."""
    for name in (*names, 'owner-tool'):
        _program(tmp_path / 'host bin', name)
    monkeypatch.setenv('PATH', os.pathsep.join([str(tmp_path / 'host bin'), os.environ['PATH']]))


@pytest.mark.parametrize(
    ('first_line', 'launched'),
    [
        ('#!/usr/bin/env fakenode', ['fakenode']),  # As Codex's npm launcher names node.
        ('#!/usr/bin/env -S fakenode --flag', ['fakenode']),
        ('#!/bin/sh', []),  # A program named by its path needs nothing on PATH.
        ('\x7fELF', []),  # A binary, as Claude Code is.
    ],
)
def test_a_build_path_holds_launchers_only_for_what_a_build_runs(
    first_line: str, launched: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _host(tmp_path, monkeypatch, 'fakenode', 'python3')  # The host's python3 is another.
    cli = _program(tmp_path / 'cli', 'agent', f'{first_line}\n')
    folder = tmp_path / 'bin'

    path = search_path(folder, str(cli))

    assert path.split(os.pathsep) == [str(folder), *SYSTEM]
    names = sorted(['deepgym', 'git', 'python', 'python3', *launched])
    assert sorted(launcher.name for launcher in folder.iterdir()) == names
    # This Python in its own environment, which a link to a venv's Python would leave.
    assert _run(folder / 'python3', '-c', 'import sys; print(sys.prefix)') == f'{sys.prefix}\n'
    if launched:
        assert _run(folder / 'fakenode', 'x') == 'fakenode x\n'


def test_deepgym_is_the_one_of_the_python_that_runs_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _host(tmp_path, monkeypatch, 'deepgym')  # Another deepgym, first on the host's PATH.
    folder = tmp_path / 'bin'

    search_path(folder, sys.executable)

    version = _run(folder / 'deepgym', '--version')
    assert version.startswith('deepgym ') and version != 'deepgym --version\n'


def test_deepgym_comes_from_the_path_when_this_python_has_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A user install puts deepgym in ~/.local/bin, not in this Python's scripts folder."""
    _host(tmp_path, monkeypatch, 'deepgym')
    monkeypatch.setattr(sysconfig, 'get_path', lambda name: str(tmp_path / 'no-scripts'))
    folder = tmp_path / 'bin'

    search_path(folder, sys.executable)

    assert _run(folder / 'deepgym', '--version') == 'deepgym --version\n'


def test_a_program_that_is_not_found_gets_no_launcher_and_no_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No git on the host's PATH: the build gets no git launcher, and the paths its commands
    may not read are found without one."""
    which = shutil.which
    monkeypatch.setattr(shutil, 'which', lambda name: None if name == 'git' else which(name))
    monkeypatch.setenv('HOME', str(tmp_path))
    folder = tmp_path / 'bin'
    workspace = tmp_path / 'projects' / 'ws'
    workspace.mkdir(parents=True)

    search_path(folder, sys.executable)
    unreadable_paths(
        workspace, tmp_path / 'b/home', 'https://example.com/s.py', None, sys.executable, {}
    )

    assert 'git' not in {launcher.name for launcher in folder.iterdir()}
