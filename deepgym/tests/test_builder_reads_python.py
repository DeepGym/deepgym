"""A command that starts the Python that runs DeepGym again, by the name the launchers give it,
as subprocess with sys.executable, multiprocessing and DeepGym's verifiers do, passes each link
on the way to it. Codex follows a link only in a folder its commands may read (0.177.1), so a
Codex build reads at most two folders for that: the environment's bin and the folder that holds
the Python's installation, such as uv's folder of Pythons, when it holds nothing but Python
installations, each when a link on the way is in it. A link anywhere else opens nothing, nor
does a home folder, a folder at the top of one or one that holds one, /Users/Shared, a folder at
the top of the file system or a disk's top folder. Claude Code follows a link's own entry and
reads none of them. The real CLIs: test_builder_reads_python_cli.py; what the folder of Pythons
may hold: test_builder_reads_pythons_only.py.
"""

import json
import pwd
import sys
import unicodedata
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym.factory import builder_reads
from deepgym.factory.builder_reads import python_folders
from tests import test_builder
from tests.test_builder import _install
from tests.test_builder_reads import claude_reads, codex_profile
from tests.test_builder_reads_links import _file, _link

source = test_builder.source  # The same fixture, bound here so pytest finds it by name.
pytestmark = test_builder.pytestmark  # The host's home is the test's folder, as there.
_ME = Path('users/me')  # The home folder, below the test's folder.
_UV = _ME / '.local/share/uv/python'
_MINOR = 'cpython-3.14/bin/python3.14'


def _pythons(folder: Path) -> None:
    """Python 3.14.2 in *folder*, as uv lays out its folder of Pythons: the version's folder,
    the link of its minor version and uv's own files and folders."""
    _file(folder / 'cpython-3.14.2' / 'bin' / 'python3.14')
    _link(folder / 'cpython-3.14', 'cpython-3.14.2')
    for name in ('.cache', '.temp'):
        (folder / name).mkdir()
    for name in ('.gitignore', '.lock'):
        _file(folder / name)


def _venv(folder: Path, python: Path) -> None:
    """An environment in *folder* whose python is a link to *python*, python3 one to python."""
    _link(folder / 'bin' / 'python', python)
    _link(folder / 'bin' / 'python3', 'python')


def _uv(root: Path) -> None:
    """uv's environment: python a link to the link of its minor version in uv's folder."""
    _pythons(root / _UV)
    _venv(root / _ME / 'venv', root / _UV / _MINOR)


def _elsewhere(root: Path) -> None:
    """The same with UV_PYTHON_INSTALL_DIR outside the home folder."""
    _pythons(root / 'pythons')
    _venv(root / _ME / 'venv', root / 'pythons' / _MINOR)


def _nosync(root: Path) -> None:
    """A project's .venv a link to the environment, kept elsewhere as iCloud's .nosync does."""
    _uv(root)
    _link(root / _ME / 'code/proj/.venv', root / _ME / 'venv')  # Below a folder at the top.


def _moved(root: Path) -> None:
    """uv's data folder moved to another disk, ~/.local/share/uv a link to it, and an
    environment made before the move."""
    _pythons(root / 'disk/uv/python')
    _link(root / _ME / '.local/share/uv', root / 'disk/uv')
    _venv(root / _ME / 'venv', root / _UV / _MINOR)


def _local_bin(root: Path) -> None:
    """An environment made with ~/.local/bin/python3.14, which uv puts there as a link."""
    _pythons(root / _UV)
    _link(root / _ME / '.local/bin/python3.14', root / _UV / _MINOR)
    _venv(root / _ME / 'venv', root / _ME / '.local/bin/python3.14')


def _stow(root: Path) -> None:
    """The same with ~/.local/bin a link to a dotfiles folder, as GNU stow folds it."""
    _pythons(root / _UV)
    _link(root / _ME / 'dotfiles/local-bin/python3.14', root / _UV / _MINOR)
    _link(root / _ME / '.local/bin', root / _ME / 'dotfiles/local-bin')
    _venv(root / _ME / 'venv', root / _ME / '.local/bin/python3.14')


def _top(root: Path) -> None:
    """uv's Pythons in a folder at the top of the home folder, ~/.pythons."""
    _pythons(root / _ME / '.pythons')
    _venv(root / _ME / 'venv', root / _ME / '.pythons' / _MINOR)


def _with_files(root: Path) -> None:
    """uv's Pythons in a folder that holds a file too, as ~/Documents/tools can."""
    _pythons(root / _ME / 'Documents/tools')
    _file(root / _ME / 'Documents/tools/notes.txt')
    _venv(root / _ME / 'venv', root / _ME / 'Documents/tools' / _MINOR)


def _homebrew(root: Path) -> None:
    """Homebrew's Python outside an environment, by its link in Homebrew's bin."""
    _file(root / 'brew/Cellar/python@3.14/3.14.2/Versions/3.14/bin/python3.14')
    _link(root / 'brew/opt/python@3.14', '../Cellar/python@3.14/3.14.2')
    _link(root / 'brew/bin/python3', '../opt/python@3.14/Versions/3.14/bin/python3.14')


_VENV = ('users/me/venv/bin/python3', 'users/me/venv')
# Each layout: how to lay it out, sys.executable, sys.prefix and sys.base_prefix there, below
# the test's folder, and the folders a Codex build reads for it.
_LAYOUTS: dict[str, tuple[Callable[[Path], None], tuple[str, str, str], list[str]]] = {
    'uv': (_uv, (*_VENV, f'{_UV}/cpython-3.14'), ['users/me/venv/bin', str(_UV)]),
    'uv elsewhere': (
        _elsewhere,
        (*_VENV, 'pythons/cpython-3.14'),
        ['users/me/venv/bin', 'pythons'],
    ),
    'nosync': (
        _nosync,
        ('users/me/code/proj/.venv/bin/python3', 'users/me/code/proj/.venv', f'{_UV}/cpython-3.14'),
        ['users/me/venv/bin', str(_UV)],
    ),
    'uv moved': (
        _moved,
        (*_VENV, 'disk/uv/python/cpython-3.14.2'),
        ['users/me/venv/bin', 'disk/uv/python'],
    ),
    '~/.local/bin': (
        _local_bin,
        (*_VENV, f'{_UV}/cpython-3.14.2'),
        ['users/me/venv/bin', str(_UV)],
    ),
    'stow': (_stow, (*_VENV, f'{_UV}/cpython-3.14.2'), ['users/me/venv/bin', str(_UV)]),
    'top of home': (_top, (*_VENV, 'users/me/.pythons/cpython-3.14.2'), ['users/me/venv/bin']),
    'beside a file': (
        _with_files,
        (*_VENV, 'users/me/Documents/tools/cpython-3.14.2'),
        ['users/me/venv/bin'],
    ),
    'Homebrew': (
        _homebrew,
        (
            'brew/bin/python3',
            'brew/opt/python@3.14/Versions/3.14',
            'brew/opt/python@3.14/Versions/3.14',
        ),
        [],
    ),
}


def _runs_on(root: Path, python: tuple[str, str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    """DeepGym runs on *python*: its sys.executable, sys.prefix and sys.base_prefix, below
    *root*."""
    executable, prefix, base = (str(root / path) for path in python)
    monkeypatch.setattr(sys, 'executable', executable)
    monkeypatch.setattr(sys, 'prefix', prefix)
    monkeypatch.setattr(sys, 'exec_prefix', prefix)
    monkeypatch.setattr(sys, 'base_prefix', base)


@pytest.mark.parametrize('layout', _LAYOUTS)
def test_codex_reads_at_most_the_environment_s_bin_and_the_python_s_folder(
    layout: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lay_out, python, folders = _LAYOUTS[layout]
    lay_out(tmp_path)
    _link(tmp_path / 'home', tmp_path / _ME)  # A home through a link, as on Silverblue.
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    _runs_on(tmp_path, python, monkeypatch)

    assert python_folders() == tuple(tmp_path.resolve() / folder for folder in folders)


@pytest.mark.parametrize(
    ('folder', 'opens'),
    [
        ('/', False),
        ('/opt', False),
        ('/opt/homebrew/opt', True),
        ('/Users', False),  # It holds a home folder.
        ('/Users/me', False),
        ('/Users/me/.pythons', False),
        ('/Users/me/.local/share/uv/python', True),
        ('/Users/you', False),  # Another user's home folder.
        ('/Users/you/.pythons', False),
        ('/Users/you/.local/share/uv/python', True),
        ('/Users/Shared', False),
        ('/Users/Shared/uv/python', True),
    ],
)
def test_no_home_folder_opens_nor_a_folder_at_its_top_or_the_top_of_the_disk(
    folder: str, opens: bool
) -> None:
    assert builder_reads._may_open(Path(folder), [Path('/Users/me'), Path('/Users/you')]) is opens


@pytest.mark.parametrize('platform', ['darwin', 'linux'])
@pytest.mark.parametrize(
    'folder',
    [
        '/VOLUMES/WORK/ME',  # The home folder itself.
        '/volumes/work',  # A folder that holds it.
        '/Volumes/Work/ME/.pythons',  # A folder at its top.
        '/users/shared',
        unicodedata.normalize('NFD', '/Users/zoé/.pythons'),  # e and a combining accent
    ],
)
def test_macos_matches_a_name_whatever_its_case_and_unicode_form(
    folder: str, platform: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """APFS matches each spelling as the folder it spells another way; Linux keeps them apart."""
    monkeypatch.setattr(sys, 'platform', platform)
    homes = [Path('/Volumes/Work/me'), Path(unicodedata.normalize('NFC', '/Users/Zoé'))]
    assert builder_reads._may_open(Path(folder), homes) is (platform != 'darwin')


def test_every_user_s_home_folder_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each home folder the system lists, its links followed, and the one this process runs
    with; never a relative one, which would be the working folder."""
    _link(tmp_path / 'linked', tmp_path / 'you')
    users = {'you': str(tmp_path / 'linked'), 'nobody': '', 'them': str(tmp_path / 'them')}
    listed = [pwd.struct_passwd((name, '*', 1, 1, '', at, '/bin/sh')) for name, at in users.items()]
    monkeypatch.setattr(pwd, 'getpwall', lambda: listed)
    home = tmp_path.resolve()  # The test's home folder.

    assert builder_reads._homes() == {home, home / 'you', home / 'them'}


@pytest.mark.parametrize('agent', ['claude', 'codex'])
def test_codex_alone_reads_them(
    agent: str, tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch, builds_dir: Path
) -> None:
    from deepgym.factory.builder import build

    _install(agent, source, 'crash', tmp_path, monkeypatch)
    _elsewhere(tmp_path)
    monkeypatch.setenv('HOME', str(tmp_path / _ME))
    _runs_on(tmp_path, _LAYOUTS['uv elsewhere'][1], monkeypatch)
    workspace = tmp_path / _ME / 'projects' / 'ws'
    workspace.parent.mkdir(parents=True)

    with pytest.raises(ValueError, match='exited with code 17'):
        build(str(source), agent, workspace, headless=True, mode='docker')

    argv = json.loads((workspace / 'argv.json').read_text())
    if agent == 'codex':
        allowed = [path for path, rule in codex_profile(argv).items() if rule == {'.': 'read'}]
    else:
        allowed = claude_reads(argv)['allowRead']
    assert (str(tmp_path.resolve() / 'pythons') in allowed) is (agent == 'codex')
