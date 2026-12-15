"""The folder that holds the Python's installation, such as uv's folder of Pythons, opens for a
Codex build only when it holds nothing but Python installations, each a folder with a
bin/python3* or a link to one, and uv's own .cache, .gitignore, .lock and .temp, none of them a
link, and never when it is the top folder of a disk. The layouts: test_builder_reads_python.py.
"""

import os
from pathlib import Path

import pytest

from deepgym.factory import builder_reads
from tests.test_builder_reads_links import _file, _link
from tests.test_builder_reads_python import _pythons


def test_the_top_folder_of_a_disk_never_opens(monkeypatch: pytest.MonkeyPatch) -> None:
    """A disk image's folder in /Volumes, which UV_PYTHON_INSTALL_DIR can name."""
    disk = Path('/Volumes/Pythons')
    monkeypatch.setattr(os.path, 'ismount', lambda path: Path(path) == disk)

    assert not builder_reads._may_open(disk, [Path('/Users/me')])
    assert builder_reads._may_open(disk / 'uv', [Path('/Users/me')])


def _uv_own_link(folder: Path, elsewhere: Path) -> None:
    """uv's .cache in *folder* a link to *elsewhere*."""
    (folder / '.cache').rmdir()
    _link(folder / '.cache', elsewhere)


@pytest.mark.parametrize(
    ('beside', 'opens'),
    [
        ('nothing', True),
        ('a file', False),
        ('a folder that is no Python', False),
        ('a folder with a bin and no python3 in it', False),
        ('a link to a folder that is no Python', False),
        ('a link to another Python', True),
        ("a link by the name of uv's own", False),
        ("Finder's hidden .DS_Store", False),
        ('a hidden .env', False),
    ],
)
def test_the_folder_of_pythons_opens_only_with_nothing_else_in_it(
    beside: str, opens: bool, tmp_path: Path
) -> None:
    folder, other = tmp_path / 'pythons', tmp_path / 'other'
    _pythons(folder)
    _pythons(other)
    extra = folder / 'extra'
    entries = {
        'nothing': lambda: None,
        'a file': lambda: _file(extra),
        'a folder that is no Python': extra.mkdir,
        'a folder with a bin and no python3 in it': lambda: _file(extra / 'bin' / 'deploy.sh'),
        'a link to a folder that is no Python': lambda: _link(extra, other / '.cache'),
        'a link to another Python': lambda: _link(extra, other / 'cpython-3.14.2'),
        "a link by the name of uv's own": lambda: _uv_own_link(folder, tmp_path),
        "Finder's hidden .DS_Store": lambda: _file(folder / '.DS_Store'),
        'a hidden .env': lambda: _file(folder / '.env'),
    }
    entries[beside]()

    assert builder_reads._pythons_only(folder) is opens


def test_a_folder_it_cannot_list_stays_closed(tmp_path: Path) -> None:
    assert not builder_reads._pythons_only(tmp_path / 'gone')
