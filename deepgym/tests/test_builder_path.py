"""A build agent's PATH: launchers for what a build runs, in the build's folder, then the system."""

import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

from deepgym.factory import builder_path
from deepgym.factory.builder_path import SYSTEM, search_path
from deepgym.factory.builder_reads import readable_paths
from deepgym.judge import sandbox_python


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
    monkeypatch.setattr(builder_path, '_node', lambda path: {})  # See test_builder_node.py.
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


@pytest.mark.parametrize(
    ('system', 'settings'), [('darwin', '/private/etc/ssl/openssl.cnf'), ('linux', '')]
)
def test_node_starts_with_openssl_settings_that_a_build_may_read_on_macos(
    system: str, settings: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Node looks for them in Homebrew's etc, or in /System/Library/OpenSSL if it is from
    nodejs.org, and does not start where it may not look. Those that a command names stay."""
    _program(tmp_path / 'host', 'node', '#!/bin/sh\necho "$OPENSSL_CONF"\n')
    monkeypatch.setenv('PATH', os.pathsep.join([str(tmp_path / 'host'), os.environ['PATH']]))
    monkeypatch.delenv('OPENSSL_CONF', raising=False)
    monkeypatch.setattr(sys, 'platform', system)
    folder = tmp_path / 'bin'

    search_path(folder, str(_program(tmp_path / 'cli', 'agent', '#!/usr/bin/env node\n')))

    assert _run(folder / 'node') == f'{settings}\n'
    monkeypatch.setenv('OPENSSL_CONF', 'own.cnf')
    assert _run(folder / 'node') == 'own.cnf\n'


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
    may read are found without one."""
    which = shutil.which
    monkeypatch.setattr(
        shutil, 'which', lambda name, path=None: None if name == 'git' else which(name, path=path)
    )
    monkeypatch.setenv('HOME', str(tmp_path))
    folder = tmp_path / 'bin'
    workspace = tmp_path / 'projects' / 'ws'
    workspace.mkdir(parents=True)

    search_path(folder, sys.executable)
    readable_paths(
        workspace, tmp_path / 'b/home', 'https://example.com/s.py', None, sys.executable, {}
    )

    assert 'git' not in {launcher.name for launcher in folder.iterdir()}


def test_each_launcher_starts_a_real_file_so_no_command_passes_a_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """git is found in ~/.local/bin, a link to a dotfiles folder as GNU stow makes it: its
    launcher starts git's own file, which the build reads alone, nothing of ~/.local. Python
    starts its own file, named as in its environment, which keeps the environment, and runs
    deepgym, never left to deepgym's #! line, whose links to Python a Codex build cannot
    follow where a folder that holds one stays closed."""
    home = tmp_path / 'home'
    git = _program(home / 'dotfiles' / 'bin', 'git')
    (home / '.local').mkdir()
    (home / '.local' / 'bin').symlink_to(git.parent)
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('PATH', os.pathsep.join([str(home / '.local/bin'), os.environ['PATH']]))
    folder = tmp_path / 'bin'

    search_path(folder, sys.executable)
    readable = readable_paths(
        tmp_path / 'ws', tmp_path / 'b/home', 'https://example.com/s.py', None, sys.executable, {}
    )

    named = Path(os.path.realpath(Path(sys.executable).parent), Path(sys.executable).name)
    python = ['-a', str(named), os.path.realpath(sys.executable)]
    assert (folder / 'python').read_text() == f'#!/bin/bash\nexec {shlex.join(python)} "$@"\n'
    script = os.path.realpath(Path(sysconfig.get_path('scripts'), 'deepgym'))
    deepgym = shlex.join([*python, script])
    assert (folder / 'deepgym').read_text() == f'#!/bin/bash\nexec {deepgym} "$@"\n'
    real = shlex.quote(str(git.resolve()))
    assert (folder / 'git').read_text() == f'#!/bin/bash\nexec {real} "$@"\n'
    assert _run(folder / 'git', 'status') == 'git status\n'
    local = (home / '.local').resolve()
    assert git.resolve() in readable
    assert not [path for path in readable if path == local or path.is_relative_to(local)]


def test_python_keeps_an_environment_reached_through_a_linked_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The environment's folder in a folder linked elsewhere, as a projects folder on another
    disk: Python is named by the environment's real folder, so no link stands before it."""
    (tmp_path / 'linked').symlink_to(sys.prefix)
    name = Path(sys.executable).name
    monkeypatch.setattr(sys, 'executable', str(tmp_path / 'linked' / 'bin' / name))
    folder = tmp_path / 'bin'

    search_path(folder, sys.executable)

    prefix = _run(folder / 'python', '-c', 'import sys; print(sys.prefix)')
    assert prefix == f'{os.path.realpath(sys.prefix)}\n'


def test_a_macos_framework_python_starts_by_its_name_which_keeps_its_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Homebrew's and python.org's Pythons are macOS framework builds, which find their
    environment by the path they start by, never by the name exec -a gives: their launchers
    start the environment's Python by its path, its links followed."""
    config = sysconfig.get_config_var

    def get_config_var(name: str) -> object:
        return 'Python' if name == 'PYTHONFRAMEWORK' else config(name)

    monkeypatch.setattr(sysconfig, 'get_config_var', get_config_var)
    folder = tmp_path / 'bin'

    search_path(folder, sys.executable)

    python = shlex.quote(sandbox_python())
    assert (folder / 'python').read_text() == f'#!/bin/bash\nexec {python} "$@"\n'
    prefix = _run(folder / 'python', '-c', 'import sys; print(sys.prefix)')
    assert prefix == f'{os.path.realpath(sys.prefix)}\n'


@pytest.mark.parametrize('linked', [False, True], ids=['home', 'home through a link'])
@pytest.mark.parametrize('entry', ['{home}', '{home}/', '.'])
def test_a_program_on_path_only_in_the_home_folder_itself_stops_the_build(
    entry: str, linked: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """~/git, a link to another git, found through PATH's entry for the home folder itself,
    also as . run from there, and with HOME naming the home folder through a link, as on
    Silverblue. A build reads nothing of the home folder itself: git found there counts only
    when PATH holds it elsewhere too."""
    home = tmp_path / 'home'
    home.mkdir()
    other = _program(tmp_path / 'tools', 'git')
    (home / 'git').symlink_to(other)
    (tmp_path / 'link').symlink_to(home)
    monkeypatch.setenv('HOME', str(tmp_path / 'link' if linked else home))
    monkeypatch.chdir(home)
    monkeypatch.setenv('PATH', entry.format(home=home))

    with pytest.raises(ValueError, match='git is on your PATH only in your home folder itself'):
        search_path(tmp_path / 'bin', sys.executable)

    monkeypatch.setenv('PATH', os.pathsep.join([entry.format(home=home), str(other.parent)]))
    search_path(tmp_path / 'bin', sys.executable)
    real = shlex.quote(str(other.resolve()))
    assert (tmp_path / 'bin' / 'git').read_text() == f'#!/bin/bash\nexec {real} "$@"\n'
