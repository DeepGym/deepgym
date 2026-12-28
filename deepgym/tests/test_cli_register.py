"""``deepgym register``: gym folders listed in DeepGym under a benchmark, and taken out."""

import json
import shlex
import shutil
import sys
from pathlib import Path

import pytest

from deepgym import registry
from deepgym.cli import main
from deepgym.exceptions import DeepGymError
from deepgym.harbor import register_tasks
from tests.conftest import ENVS_DIR
from tests.test_console import _write_multi_turn_env
from tests.trace_samples import TOO_DEEP

pytestmark = pytest.mark.usefixtures('registry_cache')


def _register(monkeypatch: pytest.MonkeyPatch, *args: object) -> None:
    """Run ``deepgym register`` with *args*; it exits 1 on an error, as every command does."""
    monkeypatch.setattr(sys, 'argv', ['deepgym', 'register', *map(str, args)])
    main()


def _gym(folder: Path) -> Path:
    """A single-turn gym that loads, in the new folder *folder*."""
    return shutil.copytree(ENVS_DIR / 'coin_change', folder)


def _ids(benchmark: str = 'local') -> list[str]:
    """The ids of the environments registered under *benchmark*, or the default one."""
    return [e['path'] for e in registry.list_environments() if e.get('benchmark') == benchmark]


def test_a_gym_folder_is_listed_with_its_own_fields_and_loads_by_its_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _gym(tmp_path / 'ledger')
    _write_multi_turn_env(tmp_path / 'fix_runs')

    _register(monkeypatch, tmp_path / 'ledger', tmp_path / 'fix_runs')

    entries = {e['path']: e for e in registry.list_environments() if e.get('benchmark')}
    assert entries['local/ledger'] == {
        'id': 'ledger',
        'path': 'local/ledger',
        'name': 'ledger',
        'type': 'coding',
        'difficulty': 'medium',
        'domain': 'coding',
        'tags': ['dynamic-programming', 'bfs'],
        'benchmark': 'local',
    }
    assert entries['local/fix_runs']['type'] == 'multi-turn'
    assert registry.load_environment('local/fix_runs').max_steps == 5
    assert capsys.readouterr().out == 'Registered local/ledger\nRegistered local/fix_runs\n'


def test_registering_again_adds_to_what_the_benchmark_has(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _register(monkeypatch, _gym(tmp_path / 'first'))
    _register(monkeypatch, _gym(tmp_path / 'second'))
    _register(monkeypatch, _gym(tmp_path / 'again' / 'first'))  # A folder of the same name.

    assert sorted(_ids()) == ['local/first', 'local/second']
    assert registry.load_environment('local/second').name == 'second'  # its link was kept
    assert registry.environment_dir('local/first').resolve() == tmp_path / 'again' / 'first'


def test_a_harbor_import_still_replaces_its_benchmark(tmp_path: Path) -> None:
    registry.register_benchmark('fx', [_gym(tmp_path / 'first')], {})
    registry.register_benchmark('fx', [_gym(tmp_path / 'second')], {})

    listed = [e['path'] for e in registry.list_environments() if e.get('benchmark') == 'fx']
    assert listed == ['fx/second']


def test_a_harbor_task_folder_imports_whatever_its_name(tmp_path: Path) -> None:
    register_tasks('fx', [_gym(tmp_path / 'task+1')])

    listed = [e['path'] for e in registry.list_environments() if e.get('benchmark') == 'fx']
    assert listed == ['fx/task+1']


def test_a_folder_that_does_not_load_is_refused_and_nothing_is_registered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    broken = tmp_path / 'broken'
    broken.mkdir()

    with pytest.raises(SystemExit) as exit_info:
        _register(monkeypatch, _gym(tmp_path / 'ledger'), broken)

    assert exit_info.value.code == 2
    assert capsys.readouterr().err.startswith(f'Error: {broken} is no gym: it has no task.md, ')
    assert _ids() == []


def test_two_folders_of_one_name_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        _register(monkeypatch, _gym(tmp_path / 'a' / 'ledger'), _gym(tmp_path / 'b' / 'ledger'))

    assert 'Two folders have one name' in capsys.readouterr().err
    assert _ids() == []


def test_a_folder_named_by_a_relative_path_is_the_folder_it_stands_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _gym(tmp_path / 'a')
    monkeypatch.chdir(_gym(tmp_path / 'b'))

    _register(monkeypatch, '../a', '.')

    assert sorted(_ids()) == ['local/a', 'local/b']
    assert registry.environment_dir('local/b').resolve() == tmp_path / 'b'
    assert capsys.readouterr().out == 'Registered local/a\nRegistered local/b\n'


def test_a_folder_name_remove_could_not_take_is_refused_and_nothing_is_registered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        _register(monkeypatch, _gym(tmp_path / 'ledger'), _gym(tmp_path / 'my gym'))

    assert "Error: Folder name 'my gym' has more than letters" in capsys.readouterr().err
    assert _ids() == []


def test_a_registered_link_in_the_cache_is_registered_as_its_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registry_cache: Path
) -> None:
    gym = _gym(tmp_path / 'ledger')
    _register(monkeypatch, gym)

    _register(monkeypatch, registry_cache / 'local' / 'ledger')
    # Not only the command: any caller that names the link gets the folder.
    registry.register_benchmark('local', [registry_cache / 'local' / 'ledger'], {}, replace=False)

    assert (registry_cache / 'local' / 'ledger').readlink() == gym
    assert registry.load_environment('local/ledger').name == 'ledger'


def test_remove_takes_one_out_and_the_last_takes_the_benchmark_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registry_cache: Path
) -> None:
    _register(monkeypatch, _gym(tmp_path / 'first'), _gym(tmp_path / 'second'))

    _register(monkeypatch, '--remove', 'local/first')
    left = _ids()
    _register(monkeypatch, '--remove', 'local/second')

    assert left == ['local/second']
    assert _ids() == [] and not (registry_cache / 'local').exists()
    assert (tmp_path / 'first' / 'task.md').is_file()  # The gym itself is left as it is.


@pytest.mark.parametrize(
    'env_id', ['local/nothing', 'local', 'local/../x', '../local/ledger', 'coin_change']
)
def test_remove_refuses_an_id_nothing_registered(
    env_id: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _register(monkeypatch, _gym(tmp_path / 'ledger'))

    with pytest.raises(SystemExit):
        _register(monkeypatch, '--remove', env_id)

    assert 'Error: No environment' in capsys.readouterr().err
    assert _ids() == ['local/ledger']


@pytest.mark.parametrize('args', [[], ['--remove', 'local/ledger', 'ledger']])
def test_it_takes_folders_or_one_removal(
    args: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        _register(monkeypatch, *args)

    assert 'Name the gym folders to register, or one id to --remove' in capsys.readouterr().err


def test_remove_leaves_a_benchmark_it_did_not_link_alone(
    monkeypatch: pytest.MonkeyPatch, registry_cache: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    downloaded = _gym(registry_cache / 'humaneval' / 'HumanEval_0')
    (registry_cache / 'humaneval' / 'registry.json').write_text('{"environments": []}\n')

    with pytest.raises(SystemExit):
        _register(monkeypatch, '--remove', 'humaneval/HumanEval_0')

    assert "Error: No environment 'humaneval/HumanEval_0' was registered" in capsys.readouterr().err
    assert (downloaded / 'task.md').is_file()


def test_a_registry_json_nested_too_deep_cannot_be_listed(registry_cache: Path) -> None:
    (registry_cache / 'registry.json').write_text(TOO_DEEP)

    with pytest.raises(DeepGymError, match='is not valid JSON: nested too deep to read'):
        registry.list_environments()


@pytest.mark.parametrize('command', ['add', 'remove'])
@pytest.mark.parametrize('written', ['', TOO_DEEP, '{}'], ids=['empty', 'too_deep', 'no_list'])
def test_a_set_whose_registry_does_not_read_is_named_and_left_as_it_is(
    tmp_path: Path,
    registry_cache: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
    written: str,
) -> None:
    _register(monkeypatch, _gym(tmp_path / 'first'))
    file = registry_cache / 'local' / 'registry.json'
    file.write_text(written)
    args = ['--remove', 'local/first'] if command == 'remove' else [_gym(tmp_path / 'second')]

    with pytest.raises(SystemExit) as exit_info:
        _register(monkeypatch, *args)

    assert exit_info.value.code == 2
    assert capsys.readouterr().err.startswith(f'Error: The registry {file} ')
    assert [link.name for link in file.parent.iterdir() if link.is_symlink()] == ['first']
    assert file.read_text() == written


def _linked(benchmark: Path) -> list[str]:
    return sorted(path.name for path in benchmark.iterdir() if path.is_symlink())


@pytest.mark.parametrize('made_by', ['register', 'harbor import'])
def test_a_set_without_its_registry_keeps_its_links_and_the_command_that_lists_them_is_printed(
    tmp_path: Path,
    registry_cache: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    made_by: str,
) -> None:
    folders = ['work/ledger', 'work/orders', 'my gyms/stock', 'work/gone']
    gyms = [_gym(tmp_path / folder) for folder in folders]
    if made_by == 'register':
        _register(monkeypatch, '--as', 'books', *gyms)
    else:
        register_tasks('books', gyms)
    # What the error on a registry.json that does not read says: move it out, register again.
    (registry_cache / 'books' / 'registry.json').rename(tmp_path / 'damaged.json')
    shutil.rmtree(tmp_path / 'work' / 'gone')  # there is nothing of it left to register
    capsys.readouterr()

    _register(monkeypatch, '--as', 'books', gyms[0])

    registered, _, command = capsys.readouterr().out.splitlines()
    assert (registered, _ids('books')) == ('Registered books/ledger', ['books/ledger'])
    assert _linked(registry_cache / 'books') == ['gone', 'ledger', 'orders', 'stock']
    words = shlex.split(command)
    assert words == ['deepgym', 'register', '--as', 'books', str(gyms[2]), str(gyms[1])]
    _register(monkeypatch, *words[2:])
    assert sorted(_ids('books')) == ['books/ledger', 'books/orders', 'books/stock']
    assert len(capsys.readouterr().out.splitlines()) == 2  # and none is left to list


def test_the_last_listed_gym_can_be_removed_beside_links_that_are_not_listed(
    tmp_path: Path, registry_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _register(monkeypatch, _gym(tmp_path / 'first'))
    (registry_cache / 'local' / 'registry.json').unlink()
    _register(monkeypatch, _gym(tmp_path / 'second'))

    _register(monkeypatch, '--remove', 'local/second')

    assert (_ids(), _linked(registry_cache / 'local')) == ([], ['first'])


def test_registering_again_writes_the_entries_there_as_they_were(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registry_cache: Path
) -> None:
    _register(monkeypatch, _gym(tmp_path / 'first'))
    file = registry_cache / 'local' / 'registry.json'
    first = json.loads(file.read_text())['environments']
    _register(monkeypatch, _gym(tmp_path / 'second'))

    assert json.loads(file.read_text())['environments'][:1] == first
