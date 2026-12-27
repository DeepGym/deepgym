"""Real runs of each CLI's sandbox for a build on a Python laid out as people lay it out, as in
test_builder_reads_cli.py. No command reads a folder on the way to that Python that holds
anything else, and the Python starts in each layout, in its environment. In a Codex build it
starts itself again unless a link on the way is in a folder its commands may not read: then
that fails with Operation not permitted, on Linux with No such file or directory. Claude Code
follows each link's own entry, on Linux only as test_builder_reads_links.py says. A test is
skipped without its CLI; run with Codex 0.177.1 and 0.180.0 and Claude Code 2.1.346 on macOS, and
with Codex 0.177.4 and 0.180.0 and Claude Code 2.1.352 on Debian 12. The rule itself:
test_builder_reads_python.py.
"""

import json
import os
import subprocess
import sys
import sysconfig
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from deepgym.judge import sandbox_python
from tests import test_builder
from tests.test_builder_reads_cli import (
    _PLATFORM,
    _claude,
    _cli,
    _codex,
    _probe,
    _record,
    got_at,
)

source = test_builder.source  # The same fixture, bound here so pytest finds it by name.
pytestmark = test_builder.pytestmark  # The host's home is the test's folder, as there.
Layout = tuple[Path, dict[str, list[str]]]  # A Python, and the reads no command may do.
_HOMEBREW = Path('/opt/homebrew/bin/python3')
_SYS = ('executable', 'prefix', 'exec_prefix', 'base_prefix')
_ASK = (
    'import json, sys, sysconfig; print(json.dumps([sys.executable, sys.prefix, '
    "sys.exec_prefix, sys.base_prefix, sysconfig.get_config_var('PYTHONFRAMEWORK')]))"
)
_AGAIN = "import subprocess, sys; subprocess.run([sys.executable, '-c', 'print(1)'], check=True)"
_SPAWN = (
    "import multiprocessing as m; p = m.get_context('spawn').Process(target=print, args=(1,)); "
    'p.start(); p.join(); print(p.exitcode)'
)


def _runs_on(python: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """This process reports what *python* reports, as DeepGym running on it would: its path,
    its prefixes and whether it is a macOS framework build."""
    asked = subprocess.run([python, '-I', '-c', _ASK], capture_output=True, text=True, check=True)
    *values, framework = json.loads(asked.stdout)
    for name, value in zip(_SYS, values, strict=True):
        monkeypatch.setattr(sys, name, value)
    config = sysconfig.get_config_var

    def get_config_var(name: str) -> object:
        return framework if name == 'PYTHONFRAMEWORK' else config(name)

    monkeypatch.setattr(sysconfig, 'get_config_var', get_config_var)


@pytest.fixture(autouse=True)
def _sysconfig_of_this_python(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """sysconfig reads its values again for the sys.prefix a test gives (GH-126789) and keeps
    them, so a later test that shows the build Linux would read them for Linux, which fails on
    macOS: put this Python back and read them for it."""
    yield
    monkeypatch.undo()
    sysconfig.get_config_vars()


def _made_up(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('made-up\n')
    return path


def _venv(python: Path, folder: Path) -> Path:
    """An environment in *folder* made by *python* started by that path, as `python3.14 -m venv`
    makes one: return its python3, whose links lead through *python*."""
    subprocess.run([str(python), '-m', 'venv', '--without-pip', str(folder)], check=True)
    return folder / 'bin' / 'python3'


def _nosync(home: Path) -> Layout:
    """A project's .venv a link to the environment, kept elsewhere as iCloud's .nosync does."""
    project = home / 'code' / 'proj'  # Below a folder at the top of the home folder.
    secret = _made_up(project / 'secret.txt')
    (project / '.venv').symlink_to(sys.prefix)
    refused = {'project file': ['read', str(secret)], 'list project': ['list', str(project)]}
    return project / '.venv' / 'bin' / 'python3', refused


def _local_bin(home: Path) -> Layout:
    """An environment made with ~/.local/bin/python3.x, a link to the Python as uv puts one."""
    real = Path(os.path.realpath(sys.executable))
    folder = home / '.local' / 'bin'
    script = _made_up(folder / 'deploy.sh')
    (folder / real.name).symlink_to(real)
    refused = {'script': ['read', str(script)], 'list ~/.local/bin': ['list', str(folder)]}
    return _venv(folder / real.name, home / 'proj' / '.venv'), refused


def _uv_moved(home: Path) -> Layout:
    """uv's data folder moved to another disk, a link left at ~/.local/share/uv, and an
    environment made before the move, through the link."""
    base = Path(os.path.realpath(sys.base_prefix))
    disk = home / 'disk' / 'uv'
    (disk / 'python').mkdir(parents=True)
    (disk / 'python' / 'cpython-3.x').symlink_to(base)
    share = home / '.local' / 'share'
    keyring = _made_up(share / 'keyrings' / 'login.keyring')
    (share / 'uv').symlink_to(disk)
    python = (
        share
        / 'uv'
        / 'python'
        / 'cpython-3.x'
        / Path(os.path.realpath(sys.executable)).relative_to(base)
    )
    refused = {'keyring': ['read', str(keyring)], 'list ~/.local/share': ['list', str(share)]}
    return _venv(python, home / 'proj' / '.venv'), refused


def _pythons(folder: Path) -> Path:
    """A copy of this Python's installation in *folder*, as uv installs one there for
    UV_PYTHON_INSTALL_DIR, with the link of its minor version and uv's own files and folders:
    return its python by that link. On macOS the copy is an APFS clone, which takes no room."""
    base = Path(os.path.realpath(sys.base_prefix))
    folder.mkdir(parents=True)
    copy = ['cp', '-cR' if _PLATFORM == 'darwin' else '-R']  # bare_host says linux everywhere.
    subprocess.run([*copy, str(base), str(folder / base.name)], check=True)
    _stands_alone(folder / base.name)
    (folder / 'cpython-3.x').symlink_to(base.name)
    for name in ('.cache', '.temp'):
        (folder / name).mkdir()
    for name in ('.gitignore', '.lock'):
        (folder / name).write_text('')
    return folder / 'cpython-3.x' / Path(os.path.realpath(sys.executable)).relative_to(base)


def _stands_alone(copy: Path) -> None:
    """Skip the test if the Python in *copy* loads its library from the folder it was copied from,
    where no command may read. GitHub's Pythons for Linux do: they name that folder by its whole
    path, where uv's name their own."""
    if _PLATFORM != 'linux':
        return
    program = copy / Path(os.path.realpath(sys.executable)).relative_to(
        os.path.realpath(sys.base_prefix)
    )
    # A build's commands get no LD_LIBRARY_PATH, which would name a folder first.
    env = {name: value for name, value in os.environ.items() if name != 'LD_LIBRARY_PATH'}
    linked = subprocess.run(['ldd', program], env=env, capture_output=True, text=True).stdout
    for line in linked.splitlines():
        if 'libpython' in line and str(copy) not in line:
            pytest.skip(f'a copy of this Python needs the original: {line.strip()}')


def _uv_own(home: Path) -> Layout:
    """uv's folder of Pythons, which holds uv's own files and folders too: it opens."""
    python = _pythons(home / '.local' / 'share' / 'uv' / 'python')
    share = home / '.local' / 'share'
    return _venv(python, home / 'proj' / '.venv'), {'list ~/.local/share': ['list', str(share)]}


def _tools(home: Path) -> Layout:
    """uv's Pythons in ~/Documents/tools, a folder that holds another file too."""
    tools = home / 'Documents' / 'tools'
    python = _pythons(tools)
    notes = _made_up(tools / 'notes.txt')
    refused = {'notes': ['read', str(notes)], 'list tools': ['list', str(tools)]}
    return _venv(python, home / 'proj' / '.venv'), refused


def _disk(home: Path) -> Layout:
    """uv's Pythons alone on a disk of their own, as UV_PYTHON_INSTALL_DIR=/Volumes/Pythons
    puts them: the test's Volumes folder stands for /Volumes."""
    disk = home / 'Volumes' / 'Pythons'
    python = _pythons(disk)
    return _venv(python, home / 'proj' / '.venv'), {'list the disk': ['list', str(disk)]}


def _homebrew(home: Path) -> Layout:
    """Homebrew's Python, by its link in Homebrew's bin."""
    if not _HOMEBREW.exists():
        pytest.skip('Homebrew has no Python here')
    return _HOMEBREW, {'list Homebrew bin': ['list', str(_HOMEBREW.parent)]}


def _homebrew_venv(home: Path) -> Layout:
    python, refused = _homebrew(home)
    return _venv(python, home / 'proj' / '.venv'), refused


# Each layout, and whether its Python starts itself again in a Codex build. In a Claude Code
# build: _starts_again.
_LAYOUTS: dict[str, tuple[Callable[[Path], Layout], bool]] = {
    'nosync': (_nosync, True),
    '~/.local/bin': (_local_bin, False),
    'uv moved': (_uv_moved, False),
    "uv's own files": (_uv_own, True),
    '~/Documents/tools': (_tools, False),
    'disk image': (_disk, False),
    'Homebrew': (_homebrew, True),
    'Homebrew venv': (_homebrew_venv, True),
}


def _starts_again(agent: str, layout: str) -> bool:
    """Whether the Python of *layout* starts itself again in a build. In one of Claude Code it
    always does on macOS. On Linux not where a link leads to more than the build reads, which
    the builder leaves out, nor where one is to a single file: Claude Code puts that file in the
    link's place, without the Python around it, or nothing, if it is below another folder at
    the top (2.1.352)."""
    if agent == 'codex':
        return _LAYOUTS[layout][1]
    return sys.platform == 'darwin' or layout not in ('uv moved', '~/.local/bin')


@pytest.mark.parametrize('agent', ['claude', 'codex'])
@pytest.mark.parametrize('layout', _LAYOUTS)
def test_commands_read_no_other_folder_on_the_way_to_python(
    agent: str, layout: str, source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _cli(agent)
    lay_out, _ = _LAYOUTS[layout]
    python, refused = lay_out(tmp_path)
    _runs_on(python, monkeypatch)
    disks, ismount = tmp_path.resolve() / 'Volumes', os.path.ismount
    monkeypatch.setattr(
        os.path, 'ismount', lambda path: Path(path).parent == disks or ismount(path)
    )
    workspace, argv, env = _record(agent, source, tmp_path, monkeypatch)
    works = _starts_again(agent, layout)
    # Where a link on the way stays closed, uv's Python 3.12 (3.12.13) starts with "Could not
    # find platform dependent libraries <exec_prefix>" on stderr; 3.14.4 with nothing. There a
    # spawn Pool of multiprocessing can hang, so the spawn runs only where it works.
    runs = {
        'python': 'python3 -c "import os, sys; print(os.path.realpath(sys.prefix))" 2>/dev/null',
        'again': f'python3 -c "{_AGAIN}"',
        **({'spawn': f'python3 -c "{_SPAWN}"'} if works else {}),
    }
    _probe(workspace, {}, refused | {name: ['run', command] for name, command in runs.items()})
    (_codex if agent == 'codex' else _claude)(workspace, argv, env)

    results = json.loads((workspace / 'probe.json').read_text())
    assert got_at(refused, results, argv) == {}
    assert results['python'] == f'ran 0: {os.path.realpath(sys.prefix)}'
    if works:
        assert (results['again'], results['spawn']) == ('ran 0: 1', 'ran 0: 1\n0')
    else:
        assert results['again'].startswith('ran 1: ')
        if sys.platform == 'darwin':
            refusal = f"[Errno 1] Operation not permitted: '{sandbox_python()}'"
            assert results['again'].endswith(refusal)
