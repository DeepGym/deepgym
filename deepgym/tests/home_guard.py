"""Run the tests in a HOME of the run's own, and fail a test that still reaches the developer's
``~/.deepgym``.

``tests/conftest.py`` imports this module before anything else, so DeepGym, and every path it binds
at import, comes in with the run's HOME (:data:`deepgym_loaded_before` names any module that came
first): what DeepGym keeps under ``~/.deepgym`` goes to a temporary folder, from this process and
from every subprocess, which inherits HOME. A live test (marked ``developer_home``) runs in the
developer's HOME, the one the run started in, its fixtures too. An audit hook fails a read, write,
listing, mkdir, rename or delete under the developer's ``~/.deepgym``, and names the path. The hook
sees this process only; a subprocess is kept away by the HOME it inherits.

PYTEST_DONT_REWRITE: imported before pytest could rewrite its asserts, and it has none.
"""

from __future__ import annotations

import os
import sys
import tempfile
from collections.abc import Generator
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

_EVENTS = frozenset(
    {
        'open',
        'sqlite3.connect',
        'os.listdir',
        'os.scandir',
        'os.mkdir',
        'os.rename',
        'os.remove',
        'os.rmdir',
    }
)
"""Audit events that read or change a path: the path is their first argument, and a rename's
target their second. ``shutil.rmtree`` opens or lists its folder before it deletes anything."""

deepgym_loaded_before = sorted(name for name in sys.modules if name.partition('.')[0] == 'deepgym')
"""The DeepGym modules loaded before the run set its HOME: their import-time paths name the
developer's."""

developer_home = Path.home()
"""The HOME the run started in: the developer's, where live tests' logins and imported tasks are."""

guarded = [str(developer_home / '.deepgym')]
"""The folders no test may reach: the developer's ``~/.deepgym``."""

RUN_HOME_PREFIX = 'deepgym-run-home-'
"""How the name of the HOME the run sets begins."""


class RealHomeError(RuntimeError):
    """A test reached a folder :data:`guarded` holds."""


def _path(arg: object) -> str | None:
    """The absolute path an audited call names in *arg*, a SQLite ``file:`` URI read as the file it
    opens; None for a file descriptor."""
    if not isinstance(arg, str | bytes | os.PathLike):
        return None
    path = os.fsdecode(arg)
    if path.startswith('file:'):
        path = unquote(urlsplit(path).path)
    return os.path.abspath(path)


def _check(event: str, args: tuple[object, ...]) -> None:
    if event not in _EVENTS:
        return
    for path in map(_path, args[:2] if event == 'os.rename' else args[:1]):
        if path and any(path == folder or path.startswith(folder + os.sep) for folder in guarded):
            raise RealHomeError(f'{event} {path}: a test reached the real ~/.deepgym')


sys.addaudithook(_check)

_run_home = tempfile.TemporaryDirectory(prefix=RUN_HOME_PREFIX, ignore_cleanup_errors=True)
_run = pytest.MonkeyPatch()
_run.setenv('HOME', _run_home.name)


def pytest_sessionstart(session: pytest.Session) -> None:
    """An xdist controller runs no test: it starts its workers in the HOME the run started in, and
    each sets a run HOME of its own."""
    if session.config.pluginmanager.has_plugin('dsession'):
        _run.undo()


def pytest_unconfigure() -> None:
    """Put HOME back as the run found it, and remove the run's."""
    _run.undo()
    _run_home.cleanup()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item: pytest.Item) -> Generator[None, object, object]:
    """Run a live test, and the fixtures it sets up and tears down, in the developer's HOME, where
    its CLIs are logged in and its imported tasks are, unguarded: what it keeps there is the
    developer's to allow."""
    if item.get_closest_marker('developer_home') is None:
        return (yield)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('HOME', str(developer_home))
        patch.setattr(sys.modules[__name__], 'guarded', [])
        return (yield)
