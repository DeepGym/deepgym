"""macOS gives each user a folder for temporary files whose path is too long for a socket in it."""

import os
import re
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from deepgym import DeepGym, judge
from deepgym.models import Environment

_POOL = """
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

def verify(solution_path, test_cases_path=None):
    with ProcessPoolExecutor(1, mp_context=get_context('forkserver')) as pool:
        return pool.submit(abs, -1).result() == 1
"""
_MANAGER = """
from multiprocessing import Manager

def verify(solution_path, test_cases_path=None):
    with Manager() as manager:
        return manager.list([1])[0] == 1
"""


@pytest.fixture
def no_runs_yet(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """As in a process that has started no run yet."""
    monkeypatch.setattr(judge, '_runs_root', [])
    yield
    judge._remove_runs_root()


@pytest.mark.skipif(sys.platform != 'darwin', reason='macOS gives each user such a folder')
@pytest.mark.parametrize('verifier', [_POOL, _MANAGER], ids=['a pool', 'a manager'])
def test_a_verifier_has_what_needs_a_socket(
    monkeypatch: pytest.MonkeyPatch, no_runs_yet: None, local_dg: DeepGym, verifier: str
) -> None:
    macos_temp = os.confstr(65537)  # _CS_DARWIN_USER_TEMP_DIR, a name that Python lacks
    monkeypatch.setattr(tempfile, 'tempdir', macos_temp)
    result = local_dg.run(Environment(task='t', verifier_code=verifier), 'x = 1')
    assert (result.score, result.error_type) == (1.0, None), result.output


@pytest.fixture
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_runs_yet: None) -> dict[str, Path]:
    """Stand-ins for macOS's own folder and /tmp, one in the first that somebody chose, and a link
    to the first, as macOS names its own by one."""
    made = {name: tmp_path.resolve() / name for name in ('macos', 'short', 'macos/chosen')}
    for folder in made.values():
        folder.mkdir()
    made['link'] = tmp_path / 'link'
    made['link'].symlink_to(made['macos'])
    monkeypatch.setattr(judge, '_MACOS_TEMP', re.compile(re.escape(str(made['macos']))))
    monkeypatch.setattr(judge, 'SHORT_TEMP', str(made['short']))
    return made


@pytest.mark.parametrize(
    ('temp', 'root'), [('macos', 'short'), ('link', 'short'), ('macos/chosen', 'macos/chosen')]
)
def test_only_the_runs_in_macos_own_folder_are_elsewhere(
    monkeypatch: pytest.MonkeyPatch, folders: dict[str, Path], temp: str, root: str
) -> None:
    monkeypatch.setattr(tempfile, 'tempdir', str(folders[temp]))
    judge.local_runs_root()
    assert len(list(folders[root].glob(f'{judge._RUNS_PREFIX}*'))) == 1


def test_a_process_that_may_not_write_there_keeps_them(
    monkeypatch: pytest.MonkeyPatch, folders: dict[str, Path]
) -> None:
    monkeypatch.setattr(tempfile, 'tempdir', str(folders['macos']))
    folders['short'].rmdir()
    assert Path(judge.local_runs_root()).parent == folders['macos']


@pytest.mark.parametrize('place', ['macos', 'short'])
def test_what_a_killed_process_left_is_removed(
    monkeypatch: pytest.MonkeyPatch, folders: dict[str, Path], place: str
) -> None:
    monkeypatch.setattr(tempfile, 'tempdir', str(folders['macos']))
    left = folders[place] / f'{judge._RUNS_PREFIX}dead'
    left.mkdir()
    (left / judge._RUNS_LOCK).touch()
    judge.local_runs_root()
    assert not left.exists()
