"""A path as its file system names it, however it was typed."""

import errno
import sys
import unicodedata
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym.folder_links import as_stored

_NAME = unicodedata.normalize('NFD', 'Résumé')  # A letter and its accent apart, as Finder has it.
_TYPED = unicodedata.normalize('NFC', _NAME)
on_macos = pytest.mark.skipif(
    sys.platform != 'darwin', reason='each spelling is a folder of its own on this system'
)


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    made = tmp_path.resolve() / _NAME
    (made / 'Notes').mkdir(parents=True)
    (made / 'task.md').touch()
    (made / 'link').symlink_to(made / 'Notes')
    return made


@on_macos
@pytest.mark.parametrize('typed', [_NAME, _TYPED, _NAME.upper(), _TYPED.lower()])
def test_a_folder_has_the_one_name_that_macos_gives_it(typed: str, folder: Path) -> None:
    given = folder.with_name(typed)
    assert as_stored(given) == folder
    assert as_stored(given / 'NOTES') == folder / 'Notes'


@on_macos
@pytest.mark.parametrize('end', ['TASK.md', 'LINK', 'new/Folder'])
def test_a_name_that_is_no_folder_stays_as_it_was_typed(end: str, folder: Path) -> None:
    assert as_stored(folder.with_name(_TYPED) / end) == folder / end


@on_macos
def test_a_path_stays_as_it_was_typed_where_macos_names_nothing(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    typed = folder.with_name(_TYPED) / 'NOTES'
    (folder / 'Notes').chmod(0)  # Closed to this user, so only the folder above has a name.
    try:
        assert as_stored(typed) == folder / 'NOTES'
    finally:
        (folder / 'Notes').chmod(0o700)
    monkeypatch.setattr('fcntl.fcntl', Mock(side_effect=OSError(errno.ENOTSUP, 'not here')))
    assert as_stored(typed) == typed


@pytest.mark.skipif(sys.platform == 'darwin', reason='macOS takes the two for one folder')
def test_on_linux_each_spelling_is_a_folder_of_its_own(folder: Path) -> None:
    assert as_stored(folder.with_name(_TYPED)) == folder.with_name(_TYPED)
    assert as_stored(folder) == folder
