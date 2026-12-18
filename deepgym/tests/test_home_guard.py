"""The run has a HOME of its own and a live test the developer's, and a test that reaches the
developer's ~/.deepgym fails."""

import os
import re
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym import exploit_db
from deepgym.console import db as console_db
from tests import home_guard

_COLLECTED_HOME = Path.home()
"""The HOME this module was collected in."""


@pytest.fixture(scope='module')
def module_home() -> Path:
    """The HOME a module fixture is set up in."""
    return Path.home()


def test_the_run_collects_and_tests_in_a_home_of_its_own(module_home: Path) -> None:
    assert Path.home() == _COLLECTED_HOME == module_home != home_guard.developer_home
    assert Path.home().name.startswith(home_guard.RUN_HOME_PREFIX)


def test_no_deepgym_module_was_loaded_before_the_run_set_its_home() -> None:
    assert home_guard.deepgym_loaded_before == []


def test_the_paths_deepgym_binds_as_it_loads_are_in_the_runs_home() -> None:
    assert console_db.DEFAULT_DB_PATH == Path.home() / '.deepgym' / 'console.db'
    assert exploit_db.DB_PATH == Path.home() / '.deepgym' / 'data' / 'exploit_results.db'


def test_the_developers_home_is_not_a_run_home_as_xdist_starts_workers_in_it() -> None:
    assert not home_guard.developer_home.name.startswith(home_guard.RUN_HOME_PREFIX)


def test_a_subprocess_a_test_starts_inherits_the_runs_home() -> None:
    command = [sys.executable, '-I', '-c', 'from pathlib import Path; print(Path.home())']
    run = subprocess.run(command, capture_output=True, text=True, check=True)

    assert run.stdout == f'{Path.home()}\n'


def test_a_run_guards_the_deepgym_folder_of_the_home_it_started_in(tmp_path: Path) -> None:
    command = [sys.executable, '-c', 'from tests import home_guard; print(home_guard.guarded)']
    run = subprocess.run(
        command,
        cwd=Path(__file__).parents[1],
        env={**os.environ, 'HOME': str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
    )

    assert run.stdout == f'{[str(tmp_path / ".deepgym")]}\n'


@pytest.fixture
def real_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A stand-in for the developer's ~/.deepgym, guarded for the test, which runs in the folder
    that holds it: a database and a folder in it, and a file beside it."""
    folder = tmp_path / 'real-home' / '.deepgym'
    (folder / 'traces').mkdir(parents=True)
    (folder / 'console.db').write_bytes(b'')
    (folder.parent / 'outside.txt').write_text('x')
    monkeypatch.chdir(folder.parent)
    monkeypatch.setattr(home_guard, 'guarded', [str(folder)])
    return folder


_REACHES: dict[str, Callable[[Path], object]] = {
    'write a file': lambda home: (home / 'new.txt').write_text('x'),
    'write a file by a relative path': lambda _: Path('.deepgym', 'new.txt').write_text('x'),
    'read a file': lambda home: (home / 'console.db').read_bytes(),
    'open a database': lambda home: sqlite3.connect(home / 'console.db'),
    'open a database read-only': lambda home: sqlite3.connect(
        f'{(home / "console.db").as_uri()}?mode=ro', uri=True
    ),
    'make a folder': lambda home: (home / 'new').mkdir(),
    'list a folder': lambda home: os.listdir(home),
    'list a folder named in bytes': lambda home: os.listdir(os.fsencode(home)),
    'scan a folder': lambda home: os.scandir(home).close(),
    'move a file in': lambda home: (home.parent / 'outside.txt').rename(home / 'moved.txt'),
    'move a file out': lambda home: (home / 'console.db').rename(home.parent / 'console.db'),
    'delete a file': lambda home: (home / 'console.db').unlink(),
    'delete a folder': lambda home: (home / 'traces').rmdir(),
    'delete a tree': lambda home: shutil.rmtree(home / 'traces'),
}


@pytest.mark.parametrize('reach', _REACHES.values(), ids=_REACHES)
def test_a_test_that_reaches_the_real_home_fails_and_names_the_path(
    real_home: Path, reach: Callable[[Path], object]
) -> None:
    with pytest.raises(home_guard.RealHomeError, match=re.escape(str(real_home))):
        reach(real_home)


def test_a_folder_beside_the_real_home_stays_the_tests(real_home: Path) -> None:
    beside = real_home.parent / '.deepgym-old'

    beside.mkdir()
    (beside / 'console.db').write_text('x')
    sqlite3.connect(real_home.parent / 'console.db').close()


@pytest.fixture(scope='module')
def live_module_home() -> Path:
    """The HOME a module fixture of a live test is set up in."""
    return Path.home()


@pytest.mark.developer_home
def test_a_live_test_and_its_fixtures_run_in_the_developers_home_unguarded(
    live_module_home: Path,
) -> None:
    assert Path.home() == live_module_home == home_guard.developer_home
    assert home_guard.guarded == []
