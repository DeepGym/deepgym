"""``deepgym harbor export`` of sets and task sets into one folder, listed in manifest.json."""

import json
import shutil
import sqlite3
import sys
from pathlib import Path

import pytest

from deepgym import __version__
from deepgym.cli import main
from deepgym.console.schemas import TaskSetCreate
from deepgym.console.taskset_store import TaskSetStore
from deepgym.harbor.export_set import MANIFEST_FILE
from deepgym.registry import entry_label, load_environment, set_entries
from deepgym.screen_tasks import resolve_screen_tasks
from deepgym.traces.schema import environment_sha256
from tests.conftest import ENVS_DIR

pytestmark = pytest.mark.usefixtures('registry_cache')

_FIXES = (
    'distinct_permutations',
    'empty_range',
    'inexact_range',
    'range_equality',
    'split_after',
    'zip_broadcast',
)
"""The environments registered under oss_python_fixes."""

_DESKTOPS = ('signup_form', 'todo_list', 'settings_tabs', 'expense_sheet', 'file_manager')
"""The built-in computer-use environments, which need a desktop."""


def _export(monkeypatch: pytest.MonkeyPatch, *args: object) -> int:
    """Run ``deepgym harbor export`` with *args*; return its exit code."""
    monkeypatch.setattr(sys, 'argv', ['deepgym', 'harbor', 'export', *map(str, args)])
    try:
        main()
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


def _register(monkeypatch: pytest.MonkeyPatch, name: str, *gyms: Path) -> None:
    """Run ``deepgym register --as NAME`` on *gyms*."""
    monkeypatch.setattr(sys, 'argv', ['deepgym', 'register', '--as', name, *map(str, gyms)])
    main()


def _listed(out: Path) -> list[dict]:
    """The tasks manifest.json in *out* lists."""
    return json.loads((out / MANIFEST_FILE).read_text(encoding='utf-8'))['tasks']


def test_a_registered_set_exports_every_environment_in_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / 'pack'

    assert _export(monkeypatch, 'oss_python_fixes', '--out', out) == 0

    assert sorted(path.name for path in out.iterdir()) == sorted([*_FIXES, MANIFEST_FILE])
    tasks = _listed(out)
    assert [task['environment'] for task in tasks] == [f'oss_python_fixes/{n}' for n in _FIXES]
    assert tasks[0] == {
        'folder': 'distinct_permutations',
        'environment': 'oss_python_fixes/distinct_permutations',
        'deepgym_version': __version__,
        'environment_sha256': environment_sha256(
            load_environment('oss_python_fixes/distinct_permutations')
        ),
        'qa': {'approval': 'none', 'checks': {}},
    }
    assert capsys.readouterr().out.splitlines() == [str(out / name) for name in _FIXES]


def test_a_set_names_each_desktop_gym_in_it_and_exports_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / 'pack'

    assert _export(monkeypatch, 'envs', '--out', out) == 1

    calls_git, *not_exported = [line for line in capsys.readouterr().err.splitlines() if line]
    assert calls_git.startswith('cli_task calls git, ')
    assert not_exported == [
        f'Not exported: {name}: {name} needs a desktop, and a Harbor task gives its agent a '
        'shell only'
        for name in _DESKTOPS
    ]
    exported = {task['environment'] for task in _listed(out)}
    builtins = {entry_label(entry) for entry in set_entries('envs')}
    assert exported == builtins - set(_DESKTOPS) and len(exported) == 32


@pytest.mark.parametrize(
    ('registered', 'name', 'members'),
    [
        # A benchmark matches first: the built-in cyber/ gyms are not in it.
        (('Cyber', 'two_sum'), 'CYBER', ['Cyber/two_sum']),
        (('Oss', 'coin_change', 'fizzbuzz'), 'oss', ['Oss/coin_change', 'Oss/fizzbuzz']),
        ((), 'OSS_Python_Fixes', [f'oss_python_fixes/{name}' for name in _FIXES]),
    ],
)
def test_screen_and_export_take_the_same_members_of_a_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registered: tuple[str, ...],
    name: str,
    members: list[str],
) -> None:
    if registered:
        benchmark, *gyms = registered
        copies = [shutil.copytree(ENVS_DIR / gym, tmp_path / gym) for gym in gyms]
        _register(monkeypatch, benchmark, *copies)

    assert _export(monkeypatch, name, '--out', tmp_path / 'pack') == 0

    assert [task['environment'] for task in _listed(tmp_path / 'pack')] == members
    assert sorted(resolve_screen_tasks([name])) == members


def test_a_set_is_a_benchmark_or_else_a_whole_folder_name_in_any_case(
    registry_cache: Path,
) -> None:
    gyms = ('coin_change', 'fizzbuzz')
    for gym in gyms:
        shutil.copytree(ENVS_DIR / gym, registry_cache / 'sample' / gym)
    entries = [{'path': f'sample/{gym}', 'benchmark': 'Mixed'} for gym in gyms]  # in capitals
    (registry_cache / 'sample' / 'registry.json').write_text(json.dumps(entries), encoding='utf-8')
    builtins = [entry_label(entry) for entry in set_entries('ENVS')]  # no name starts envs/

    assert {'coin_change', 'fizzbuzz', 'oss_python_fixes/distinct_permutations'} <= set(builtins)
    assert [entry_label(e) for e in set_entries('mixed')] == [f'sample/{gym}' for gym in gyms]
    assert [entry_label(e) for e in set_entries('OSS_Python_Fixes')] == [
        f'oss_python_fixes/{name}' for name in _FIXES
    ]
    assert set_entries('oss_python') == []


@pytest.mark.parametrize(
    ('names', 'label'),
    [
        (('jq_repair', 'jq_repair/jq_784'), 'jq_repair/jq_784'),
        (('Coin_Change', 'coin_change'), 'coin_change'),
    ],
)
def test_an_environment_named_twice_is_exported_once_under_its_label(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    names: tuple[str, str],
    label: str,
) -> None:
    out = tmp_path / 'pack'

    assert _export(monkeypatch, *names, '--out', out) == 0

    folder = label.rpartition('/')[2]
    assert capsys.readouterr().out.splitlines() == [str(out / folder)]
    assert [(task['folder'], task['environment']) for task in _listed(out)] == [(folder, label)]


def test_a_taskset_exports_what_it_can_and_names_what_it_cannot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    db, out = tmp_path / 'console.db', tmp_path / 'pack'
    pack = TaskSetCreate(name='pack', environments=['coin_change', 'signup_form', 'gone/away'])
    taskset = TaskSetStore(db).create(pack)

    assert _export(monkeypatch, '--taskset', taskset.id, '--db', db, '--out', out) == 1

    assert [task['folder'] for task in _listed(out)] == ['coin_change']
    err = capsys.readouterr().err
    assert (
        'Not exported: signup_form: signup_form needs a desktop, and a Harbor task gives its '
        'agent a shell only\n'
    ) in err
    assert "Not exported: gone/away: Environment 'gone/away' not found." in err


@pytest.mark.parametrize(
    ('args', 'ends', 'error'),
    [
        ([], 2, 'Error: name the environments to export, or a --taskset\n'),
        (['--taskset', 'nope'], 2, "Error: No task set 'nope' in "),
        (['signup_form'], 1, 'Not exported: signup_form: signup_form needs a desktop'),
    ],
)
def test_export_needs_something_to_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    args: list[str],
    ends: int,
    error: str,
) -> None:
    TaskSetStore(tmp_path / 'console.db')  # an empty database

    code = _export(monkeypatch, *args, '--db', tmp_path / 'console.db', '--out', tmp_path / 'out')

    assert code == ends
    assert error in capsys.readouterr().err
    assert not (tmp_path / 'out').exists()


def test_a_taskset_is_read_without_changing_the_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    db, gone, out = tmp_path / 'notes.db', tmp_path / 'gone.db', tmp_path / 'out'
    conn = sqlite3.connect(db)
    conn.execute('CREATE TABLE notes (body TEXT)')
    conn.commit()
    conn.close()
    before = db.read_bytes()

    assert _export(monkeypatch, '--taskset', 'abc', '--db', db, '--out', out) == 2
    assert _export(monkeypatch, '--taskset', 'abc', '--db', gone, '--out', out) == 2

    assert db.read_bytes() == before
    assert not gone.exists()
    assert capsys.readouterr().err.splitlines() == [
        f"Error: No task set 'abc' in {db}",
        f'Error: No DeepGym UI database at {gone}',
    ]


def test_a_taskset_is_read_from_a_database_in_a_folder_it_cannot_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / 'readonly'
    db = folder / 'console.db'  # the console's WAL database, which needs a -shm file to read
    taskset = TaskSetStore(db).create(TaskSetCreate(name='pack', environments=['coin_change']))
    folder.chmod(0o555)
    try:
        code = _export(monkeypatch, '--taskset', taskset.id, '--db', db, '--out', tmp_path / 'out')
    finally:
        folder.chmod(0o755)

    assert code == 0
    assert [task['folder'] for task in _listed(tmp_path / 'out')] == ['coin_change']


def test_a_taskset_is_read_from_the_default_database_without_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / 'console.db'
    taskset = TaskSetStore(db).create(TaskSetCreate(name='pack', environments=['fizzbuzz']))
    monkeypatch.setattr('deepgym.console.db.DEFAULT_DB_PATH', db)

    assert _export(monkeypatch, '--taskset', taskset.id, '--out', tmp_path / 'out') == 0

    assert [task['folder'] for task in _listed(tmp_path / 'out')] == ['fizzbuzz']
