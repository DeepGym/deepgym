"""Which gyms stand side by side in a benchmark: names the file system takes for one, names that
are no plain ones, and what else can lie in the benchmark's folder."""

import json
import os
import unicodedata
from pathlib import Path

import pytest

from deepgym import registry


def _gym(folder: Path) -> Path:
    folder.mkdir(parents=True)
    return folder


def _add(*gyms: Path) -> Path:
    return registry.register_benchmark('local', gyms, {}, replace=False)


def _import(*gyms: Path) -> Path:
    return registry.register_benchmark('local', gyms, {})


def _state(cache: Path) -> tuple[dict[str, Path], list[str]]:
    """Where the links of the benchmark ``local`` lead, and the gyms it lists."""
    root = cache / 'local'
    links = {path.name: path.readlink() for path in root.glob('*') if path.is_symlink()}
    file = root / 'registry.json'
    entries = json.loads(file.read_text())['environments'] if file.exists() else []
    return links, sorted(entry['id'] for entry in entries)


def _ignore_letter_case(cache: Path) -> None:
    """Let DeepGym's folder be on a file system that ignores letter case, as a Mac's mostly does:
    it asks for its own folder in capitals."""
    cache.with_name(cache.name.upper()).mkdir(exist_ok=True)


@pytest.mark.parametrize('how', ['one_after_the_other', 'in_one_command', 'in_one_import'])
@pytest.mark.parametrize(
    ('name', 'same'),
    [('ledger', 'Ledger'), ('café', unicodedata.normalize('NFD', 'café'))],
    ids=['letter_case', 'composed_letter'],
)
def test_two_names_that_are_one_to_the_file_system_are_refused_and_nothing_changes(
    registry_cache: Path, tmp_path: Path, name: str, same: str, how: str
) -> None:
    _ignore_letter_case(registry_cache)
    first, second = _gym(tmp_path / 'a' / name), _gym(tmp_path / 'b' / same)
    given = [first, second]
    if how == 'one_after_the_other':
        _add(given.pop(0))
    before = _state(registry_cache)

    with pytest.raises(ValueError, match='the same name|have one name'):
        (_import if how == 'in_one_import' else _add)(*given)

    assert _state(registry_cache) == before


def test_names_in_two_letter_cases_are_two_gyms_only_where_the_file_system_tells_them_apart(
    registry_cache: Path, tmp_path: Path
) -> None:
    gyms = {'ledger': _gym(tmp_path / 'a' / 'ledger'), 'Ledger': _gym(tmp_path / 'b' / 'Ledger')}
    _add(gyms['ledger'])

    if registry_cache.with_name('CACHE').exists():
        with pytest.raises(ValueError, match='the same name'):
            _add(gyms.pop('Ledger'))
    else:
        _add(gyms['Ledger'])

    assert _state(registry_cache) == (gyms, sorted(gyms))


@pytest.mark.parametrize('ignored', [False, True], ids=['as_it_is', 'letter_case_ignored'])
def test_a_task_renamed_in_letter_case_alone_is_imported_again(
    registry_cache: Path, tmp_path: Path, ignored: bool
) -> None:
    if ignored:
        _ignore_letter_case(registry_cache)
    _import(_gym(tmp_path / 'x' / 'task-a'), _gym(tmp_path / 'x' / 'task-b'))
    renamed = _gym(tmp_path / 'y' / 'Task-A')

    _import(renamed)

    assert _state(registry_cache) == ({'Task-A': renamed}, ['Task-A'])


def test_a_linked_gym_is_listed_again_whatever_its_name(
    registry_cache: Path, tmp_path: Path
) -> None:
    task = _gym(tmp_path / 'two words')  # a new one would be refused: no id could remove it
    _import(task).unlink()

    _add(*registry.unlisted_folders('local'))

    assert _state(registry_cache) == ({'two words': task}, ['two words'])


@pytest.mark.skipif(os.geteuid() == 0, reason='root enters any folder')
def test_a_link_into_a_folder_the_user_may_not_enter_is_no_unlisted_gym(
    registry_cache: Path, tmp_path: Path
) -> None:
    locked = _gym(tmp_path / 'locked' / 'gym').parent
    (_add(_gym(tmp_path / 'ledger')).parent / 'gym').symlink_to(locked / 'gym')
    locked.chmod(0)
    try:
        assert registry.unlisted_folders('local') == []
    finally:
        locked.chmod(0o755)


def test_an_entry_whose_id_is_a_number_stays(registry_cache: Path, tmp_path: Path) -> None:
    _ignore_letter_case(registry_cache)
    file = _add(_gym(tmp_path / '7'))
    file.write_text(json.dumps({'environments': [{'id': 7, 'path': 'local/7'}]}))  # by hand

    _add(_gym(tmp_path / 'ledger'))

    ids = [entry['id'] for entry in json.loads(file.read_text())['environments']]
    assert ids == [7, 'ledger']


def test_what_a_mac_leaves_in_a_folder_it_showed_makes_it_no_other_benchmark(
    registry_cache: Path, tmp_path: Path
) -> None:
    ledger, orders = _gym(tmp_path / 'ledger'), _gym(tmp_path / 'orders')
    (_add(ledger).parent / '.DS_Store').touch()

    _add(orders)

    assert _state(registry_cache) == ({'ledger': ledger, 'orders': orders}, ['ledger', 'orders'])
