"""Commands that change a benchmark at the same moment do it one after the other."""

import argparse
import errno
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from deepgym import cli_register, registry
from tests.conftest import ENVS_DIR


@pytest.fixture
def listed(registry_cache: Path, tmp_path: Path) -> Path:
    """The registry.json of the benchmark ``local``, which has the gyms a and b."""
    for name in 'abcdef':
        (tmp_path / name).mkdir()
    return registry.register_benchmark('local', [tmp_path / 'a', tmp_path / 'b'], {})


def _add(gym: Path) -> Path:
    return registry.register_benchmark('local', [gym], {}, replace=False)


def _state(listed: Path) -> tuple[list[str], list[str]]:
    """The gyms the benchmark lists, and those it links."""
    entries = json.loads(listed.read_text())['environments']
    links = [path.name for path in listed.parent.iterdir() if path.is_symlink()]
    return sorted(entry['id'] for entry in entries), sorted(links)


def test_of_several_commands_at_once_none_undoes_another(
    listed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write = registry.write_registry

    def slowly(path: Path, entries: dict) -> None:
        time.sleep(0.05)  # by now every other command would have read the file this one replaces
        write(path, entries)

    monkeypatch.setattr(registry, 'write_registry', slowly)
    with ThreadPoolExecutor() as pool:
        commands = [pool.submit(_add, tmp_path / name) for name in 'cdef']
        commands.append(pool.submit(registry.unregister_environment, 'local/a'))
    for command in commands:
        command.result()

    assert _state(listed) == (['b', 'c', 'd', 'e', 'f'], ['b', 'c', 'd', 'e', 'f'])


@pytest.mark.parametrize(
    'command',
    [
        pytest.param(lambda gyms: _add(gyms / 'c'), id='register'),
        pytest.param(lambda gyms: registry.unregister_environment('local/b'), id='remove'),
        pytest.param(
            lambda gyms: registry.register_benchmark('local', [gyms / 'c'], {}), id='harbor_import'
        ),
        pytest.param(lambda gyms: registry.unlisted_folders('local'), id='unlisted'),
    ],
)
def test_a_command_changes_and_says_nothing_before_the_one_at_work_is_done(
    listed: Path, tmp_path: Path, command: Callable[[Path], object]
) -> None:
    with ThreadPoolExecutor() as pool:
        with registry._one_at_a_time():
            waiting = pool.submit(command, tmp_path)
            time.sleep(0.2)
            assert (waiting.done(), _state(listed)) == (False, (['a', 'b'], ['a', 'b']))
        waiting.result(timeout=10)


def test_nobody_waits_while_a_command_looks_up_and_loads_gyms(
    listed: Path, registry_cache: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unheld = set()

    def watched(slow: Callable[..., object]) -> Callable[..., object]:
        def run(*args: object, **options: object) -> object:
            folder = os.open(registry_cache, os.O_RDONLY)
            fcntl.flock(folder, fcntl.LOCK_EX | fcntl.LOCK_NB)  # fails while a command holds it
            os.close(folder)
            unheld.add(slow.__name__)
            return slow(*args, **options)

        return run

    gym = shutil.copytree(ENVS_DIR / 'coin_change', tmp_path / 'ledger')
    (listed.parent / 'c').symlink_to(tmp_path / 'c')  # one that is not listed is looked up too
    monkeypatch.setattr(Path, 'resolve', watched(Path.resolve))
    monkeypatch.setattr(
        cli_register, 'load_environment_dir', watched(registry.load_environment_dir)
    )

    cli_register.run(argparse.Namespace(folders=[gym], benchmark='local', remove=None))

    assert unheld == {'resolve', 'load_environment_dir'}


def test_a_benchmark_that_went_while_a_command_waited_is_made_anew(
    listed: Path, tmp_path: Path
) -> None:
    with ThreadPoolExecutor() as pool:
        with registry._one_at_a_time():
            waiting = [pool.submit(_add, tmp_path / 'c')]
            time.sleep(0.2)
            shutil.rmtree(listed.parent)  # as with the last gym
            waiting.append(pool.submit(_add, tmp_path / 'd'))
            time.sleep(0.2)
            assert not listed.parent.exists()  # the one that came later waits as well
        for command in waiting:
            command.result(timeout=10)

    assert _state(listed) == (['c', 'd'], ['c', 'd'])


def test_a_benchmark_that_is_gone_has_no_unlisted_gyms(registry_cache: Path) -> None:
    assert registry.unlisted_folders('local') == []


HOLDER = """
import sys, time
from pathlib import Path
from deepgym import registry

registry._get_cache_dir = lambda: Path(sys.argv[1])
with registry._one_at_a_time():
    print('at work', flush=True)
    time.sleep(30)
"""


def test_a_command_goes_on_when_the_one_it_waits_for_is_killed(
    listed: Path, registry_cache: Path, tmp_path: Path
) -> None:
    command = [sys.executable, '-c', HOLDER, str(registry_cache)]
    with ThreadPoolExecutor() as pool, subprocess.Popen(command, stdout=subprocess.PIPE) as holder:
        assert holder.stdout.readline() == b'at work\n'
        waiting = pool.submit(_add, tmp_path / 'c')
        time.sleep(0.2)
        assert not waiting.done()
        holder.kill()
        waiting.result(timeout=10)

    assert _state(listed) == (['a', 'b', 'c'], ['a', 'b', 'c'])


@pytest.mark.parametrize('refused', ['open', 'flock'])
def test_where_a_folder_cannot_be_locked_a_command_does_its_work_without(
    listed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refused: str
) -> None:
    opened = os.open

    def no_folder(path: Path, *args: int, **options: int) -> int:
        if os.path.isdir(path):  # as on Windows
            raise PermissionError(errno.EACCES, 'Permission denied', str(path))
        return opened(path, *args, **options)

    def no_lock(fd: int, operation: int) -> None:  # as on some network drives
        raise OSError(errno.EBADF, 'Bad file descriptor')

    if refused == 'open':
        monkeypatch.setattr(os, 'open', no_folder)
    else:
        monkeypatch.setattr(fcntl, 'flock', no_lock)
    _add(tmp_path / 'c')

    assert _state(listed) == (['a', 'b', 'c'], ['a', 'b', 'c'])
