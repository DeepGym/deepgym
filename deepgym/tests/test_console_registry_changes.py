"""The gym lists of a running DeepGym UI. Each answer reads the registry as it is then, so what
changed on disk is in the next one, and neither an odd folder nor an error stops a list. While a
registry.json does not read, each page that needs it is told which file, why and what to do."""

import os
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym import registry
from deepgym.console import yours
from deepgym.console.run_store import RunStore
from deepgym.qa.report import QAReport, write_report
from tests.conftest import ENVS_DIR
from tests.console_client import make_client
from tests.test_console import _judged
from tests.test_console_yours import _listed, _traced
from tests.test_registry_lookups import benchmark

AT_ONCE = ('/api/environments', '/api/unregistered', '/api/qa')
"""The lists an open page asks for at the same moment."""
RUN_LISTS = ('/api/runs', '/api/runs/stats', '/api/runs/groups', '/api/attempts')
PAGES = {
    'overview': ('/api/traces?limit=40', '/api/qa', '/api/environments'),
    'environments': ('/api/environments', '/api/qa'),
    'environment': ('/api/environments/todo_list', '/api/environments', '/api/qa'),
    'qa': ('/api/qa', '/api/environments'),
    'qa_report': ('/api/qa?environment=todo_list',),
    'runs': ('/api/attempts',),
    'traces': ('/api/traces',),
    'trace': ('/api/traces/todo_list',),
}
"""What each page asks for that needs the registry."""


@pytest.fixture()
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The DeepGym folder, in a HOME of its own that a second process can share."""
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    folder = tmp_path / 'home' / '.deepgym' / 'environments'
    folder.mkdir(parents=True)
    return folder


@pytest.fixture()
def client(cache: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'qa'))
    return make_client(tmp_path)


@pytest.fixture()
def gym(client: TestClient, tmp_path: Path) -> Path:
    """A gym in a folder of its own, which a trace and a QA report name."""
    folder = tmp_path / 'gyms' / 'ledger'
    folder.mkdir(parents=True)
    (folder / 'task.md').write_text('Balance the ledger.\n')
    (folder / 'verifier.py').write_text('return 1.0\n')
    _traced(tmp_path, 'ledger')
    write_report(QAReport.from_run('local/ledger', []))
    return folder


def _answers(client: TestClient) -> tuple[set[str], list[str], set[str]]:
    """The gyms listed, those a trace names that are not registered, and those checked."""
    environments, unregistered, checked = AT_ONCE
    return _listed(client, environments), client.get(unregistered).json(), _listed(client, checked)


def _runs_shown(client: TestClient) -> int:
    return client.get('/api/runs/stats').json()['current']['runs']


@contextmanager
def _leaves_the_lock_free() -> Iterator[None]:
    """Check that the request made here, which fails, leaves the lists' lock free. One still held
    is released, else every later request in this test run would wait for it."""
    yield
    if held := yours.one_list.locked():
        yours.one_list.release()
    assert not held


def _deepgym(*args: object) -> None:
    """Run a deepgym command in a second process."""
    command = [sys.executable, '-c', 'from deepgym.cli import main; main()', *map(str, args)]
    env = os.environ | {'PYTHONPATH': str(ENVS_DIR.parents[1])}
    subprocess.run(command, env=env, check=True, capture_output=True)


def test_a_gym_a_second_process_registers_and_removes(client: TestClient, gym: Path) -> None:
    before = _answers(client)
    _deepgym('register', gym)
    registered = _answers(client)
    _deepgym('register', '--remove', 'local/ledger')

    assert before == (set(), ['ledger'], set())
    assert registered == ({'local/ledger'}, [], {'local/ledger'})
    assert _answers(client) == before


def test_an_edited_registry_file_of_the_same_size_and_time(client: TestClient, gym: Path) -> None:
    file = registry.register_benchmark('local', [gym], {'name': 'Ledger'})
    before = client.get('/api/environments').json()
    written = file.stat()
    file.write_text(file.read_text().replace('Ledger', 'Budget'))
    os.utime(file, ns=(written.st_atime_ns, written.st_mtime_ns))

    after = client.get('/api/environments').json()

    assert file.stat().st_size == written.st_size
    assert [[row['name'] for row in rows] for rows in (before, after)] == [['Ledger'], ['Budget']]


def test_a_deleted_gym_folder(client: TestClient, cache: Path, tmp_path: Path) -> None:
    (copied,) = benchmark(cache, 'bench', 1)
    _traced(tmp_path, 'task_0')
    before = _answers(client)
    shutil.rmtree(copied)

    # The benchmark still lists it, but its name loads nothing any more.
    assert before == ({'bench/task_0'}, [], set())
    assert _answers(client) == ({'bench/task_0'}, ['task_0'], set())


def test_a_folder_that_becomes_a_starter_examples(client: TestClient, tmp_path: Path) -> None:
    _judged(tmp_path / 'console.db', 'mine/coin_change', 1)
    shown = _runs_shown(client)
    registry.register_benchmark('mine', [ENVS_DIR / 'coin_change'], {})

    assert (shown, _runs_shown(client)) == (1, 0)


def test_a_copy_of_a_starter_example_put_in_the_deepgym_folder(
    client: TestClient, cache: Path, tmp_path: Path
) -> None:
    _judged(tmp_path / 'console.db', 'shop', 1)
    shown = _runs_shown(client)
    shutil.copytree(ENVS_DIR / 'coin_change', cache / 'copies' / 'shop')

    assert (shown, _runs_shown(client)) == (1, 0)


@pytest.mark.skipif(os.geteuid() == 0, reason='root can open any folder')
def test_a_folder_you_may_not_enter_fails_no_list(
    client: TestClient, cache: Path, tmp_path: Path
) -> None:
    locked, shut = tmp_path / 'locked', cache / 'shut'
    for folder in ('ledger', 'set'):
        (locked / folder).mkdir(parents=True)
    (locked / 'registry.json').write_text('[]')
    registry.register_benchmark('local', [locked / 'ledger'], {})  # a link to a gym
    (cache / 'set').symlink_to(locked / 'set')  # one to a set's folder
    (cache / 'other').mkdir()
    (cache / 'other' / 'registry.json').symlink_to(locked / 'registry.json')  # and to a registry
    shut.mkdir()  # not a link: one in the DeepGym folder itself
    benchmark(cache, 'zeta', 1)
    for name in ('notes', 'zeta/task_0'):  # looked for in every set, and past the linked gym
        _judged(tmp_path / 'console.db', name, 1)
    for folder in (locked, shut):
        folder.chmod(0)
    try:
        answered = {path: client.get(path).status_code for path in (*AT_ONCE, *RUN_LISTS)}
    finally:
        for folder in (locked, shut):
            folder.chmod(0o700)

    assert answered == dict.fromkeys((*AT_ONCE, *RUN_LISTS), 200)


def test_an_entry_whose_path_is_no_text_fails_no_list(
    client: TestClient, cache: Path, tmp_path: Path
) -> None:
    (cache / 'a').mkdir()
    (cache / 'a' / 'registry.json').write_text('[{"id": "odd", "path": 7}]')
    benchmark(cache, 'zeta', 1)
    _judged(tmp_path / 'console.db', 'zeta/task_0', 1)  # looked for past the odd entry

    answered = {path: client.get(path).status_code for path in (*AT_ONCE, *RUN_LISTS)}

    assert answered == dict.fromkeys((*AT_ONCE, *RUN_LISTS), 200)


@pytest.fixture(params=['broken', 'unreadable'])
def unread(request: pytest.FixtureRequest, cache: Path) -> tuple[Path, str]:
    """A registry.json that does not read, and what the user is told of it."""
    benchmark(cache, 'bench', 1)
    file = cache / 'bench' / 'registry.json'
    if request.param == 'broken':
        file.write_text('[{"id": "task_0", "path": ')
        why = 'is not valid JSON: Expecting value: line 1 column 27 (char 26)'
    elif os.geteuid() == 0:
        pytest.skip('root reads any file')
    else:
        file.chmod(0)
        why = "can't be read: Permission denied"
    return file, (
        f'The registry {file} {why}. Repair it, or move it out of the DeepGym folder and '
        'register or import its gyms again, then reload the page or rerun the command.'
    )


@pytest.mark.parametrize('asked', PAGES.values(), ids=PAGES)
def test_a_page_is_told_which_registry_does_not_read_and_what_to_do(
    client: TestClient, unread: tuple[Path, str], tmp_path: Path, asked: tuple[str, ...]
) -> None:
    _traced(tmp_path, 'todo_list')
    for path in asked:
        with _leaves_the_lock_free():
            answer = client.get(path)
        assert (path, answer.status_code, answer.json()) == (path, 500, {'detail': unread[1]})


@pytest.mark.parametrize('way', ['repaired', 'moved_away'])
def test_every_page_works_again_once_the_registry_is(
    client: TestClient, unread: tuple[Path, str], tmp_path: Path, way: str
) -> None:
    file, _ = unread
    _traced(tmp_path, 'todo_list')
    asked = {path for paths in PAGES.values() for path in paths}
    for path in asked:
        with _leaves_the_lock_free():
            assert client.get(path).status_code == 500
    file.rename(tmp_path / 'kept.json')
    if way == 'repaired':
        file.write_text('[{"id": "task_0", "path": "bench/task_0"}]')

    assert {path: client.get(path).status_code for path in asked} == dict.fromkeys(asked, 200)


def test_the_counts_leave_out_the_examples_while_a_registry_does_not_read(
    client: TestClient, unread: tuple[Path, str], tmp_path: Path
) -> None:
    for name in ('coin_change', 'todo_list', 'bench/task_0'):
        _judged(tmp_path / 'console.db', name, 1)

    listed = {run['environment'] for run in client.get('/api/runs').json()['runs']}
    groups = client.get('/api/runs/groups').json()['groups']

    assert (_runs_shown(client), listed) == (2, {'todo_list', 'bench/task_0'})
    assert sorted(group['environments'] for group in groups) == [['bench/task_0'], ['todo_list']]
    # Only a gym of the registry that does not read is unknown.
    assert client.get('/api/unregistered').json() == ['bench/task_0']


def test_the_lists_a_page_asks_for_at_once_are_worked_out_one_at_a_time(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    page, working, most = RunStore.page, 0, 0

    def slow(*args: object) -> object:
        nonlocal working, most
        working += 1
        most = max(most, working)
        time.sleep(0.05)
        working -= 1
        return page(*args)

    monkeypatch.setattr(RunStore, 'page', slow)  # each list asks which gyms you ran
    with ThreadPoolExecutor(len(AT_ONCE)) as pool:
        answers = [answer.json() for answer in pool.map(client.get, AT_ONCE)]

    assert (answers, most) == ([[], [], []], 1)


def test_a_list_that_fails_does_not_hold_up_the_next(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: object) -> None:
        raise RuntimeError('the runs do not read')

    monkeypatch.setattr(RunStore, 'page', broken)
    for path in AT_ONCE:
        with _leaves_the_lock_free(), pytest.raises(RuntimeError, match='the runs do not read'):
            client.get(path)
