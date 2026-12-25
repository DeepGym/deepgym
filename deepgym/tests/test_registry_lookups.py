"""Which gym a name stands for, and how much work finding it takes: an open Overview asks for
hundreds of names every few seconds."""

import json
import os
import shutil
from pathlib import Path

import pytest

from deepgym import registry
from deepgym.exceptions import DeepGymError
from tests.conftest import ENVS_DIR

GYM_FILES = (
    ('task.md', 'verifier.py'),
    ('task.md', 'test_patch.diff'),
    ('task.toml', 'instruction.md', 'tests/test.sh'),
)
"""The files that make a folder a gym: DeepGym's own two kinds, and a Harbor task."""


def write_files(folder: Path, names: tuple[str, ...]) -> None:
    for name in names:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text('')


def benchmark(cache: Path, name: str, count: int) -> list[Path]:
    """Copy benchmark *name* with *count* gyms into the DeepGym folder, as an import script
    does; return the gyms' folders."""
    gyms = [cache / name / f'task_{number}' for number in range(count)]
    for gym in gyms:
        (gym / 'files' / 'data').mkdir(parents=True)
        write_files(gym, GYM_FILES[0])
    entries = [{'id': gym.name, 'path': f'environments/{name}/{gym.name}'} for gym in gyms]
    (cache / name / 'registry.json').write_text(json.dumps(entries))
    return gyms


def _calls(monkeypatch: pytest.MonkeyPatch, name: str) -> list[object]:
    """Record the first argument of each call of the registry's own function *name*."""
    original, calls = getattr(registry, name), []

    def recorded(first: object, *rest: object) -> object:
        calls.append(first)
        return original(first, *rest)

    monkeypatch.setattr(registry, name, recorded)
    return calls


class TestWork:
    def test_many_names_take_one_pass_over_the_registry(
        self, registry_cache: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        benchmark(registry_cache, 'bench', 5)
        entries = registry.list_environments()
        read = _calls(monkeypatch, '_entry_tokens')

        found = registry.entries_among(['task_1', 'bench/task_3', 'notes', 'ledger', 'todo_list'])

        assert len(read) == len(entries)
        assert {name: entry['path'] for name, entry in found.items()} == {
            'task_1': 'environments/bench/task_1',
            'bench/task_3': 'environments/bench/task_3',
            'todo_list': registry.registered_entry('todo_list')['path'],
        }

    def test_the_search_ends_once_every_name_has_its_entry(
        self, registry_cache: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        benchmark(registry_cache, 'bench', 60)
        looked_up = _calls(monkeypatch, '_find_env_dir')

        assert registry.examples_among(['coin_change']) == {'coin_change'}
        assert len(looked_up) < 60  # the library's gyms come first in the registry

    def test_only_the_folders_asked_about_are_resolved(
        self, registry_cache: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        last = benchmark(registry_cache, 'bench', 60)[-1]
        resolved, resolve = [], Path.resolve
        monkeypatch.setattr(
            Path,
            'resolve',
            lambda path, strict=False: resolved.append(path) or resolve(path, strict),
        )

        assert list(registry.entries_among(['task_59'])) == ['task_59']
        assert set(resolved) == {last}

    def test_names_that_load_no_folder_look_up_no_entrys_folder(
        self, registry_cache: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        looked_up = _calls(monkeypatch, '_find_env_dir')

        assert registry.entries_among(['notes', 'ledger']) == {}
        assert sorted(looked_up) == ['ledger', 'notes']

    def test_a_copied_benchmarks_gyms_are_not_searched_for_registries(
        self, registry_cache: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        gyms = benchmark(registry_cache, 'bench', 3)
        registry.register_benchmark('local', gyms, {})  # three links
        looked_into = _calls(monkeypatch, '_is_gyms_own')
        searched, scandir = [], os.scandir
        monkeypatch.setattr(
            os, 'scandir', lambda path: searched.append(Path(path)) or scandir(path)
        )

        registry.list_environments()

        assert registry_cache / 'bench' in searched
        assert [path for path in searched if any(path.is_relative_to(gym) for gym in gyms)] == []
        assert [path for path in looked_into if os.path.islink(path)] == []


def test_every_other_folder_is_searched_at_any_depth(registry_cache: Path) -> None:
    # The DeepGym folder's own registry lists a gym with the name of a benchmark's folder.
    own = [{'id': 'bench', 'path': 'local/bench'}]
    (registry_cache / 'registry.json').write_text(json.dumps(own))
    for name in ('bench', 'bench/extra', 'team/deep'):
        benchmark(registry_cache, name, 1)

    copied = [entry['path'] for entry in registry.list_environments()]

    # Its own first, then each in the order of its registry's path.
    assert copied[-4:] == [
        'local/bench',
        'environments/bench/extra/task_0',
        'environments/bench/task_0',
        'environments/team/deep/task_0',
    ]


@pytest.mark.parametrize('own', ['{"packages": []}', '[{"name": "left-pad"}]', '7'])
@pytest.mark.parametrize('files', GYM_FILES, ids='+'.join)
@pytest.mark.parametrize('place', ['bench/task_0', 'bench/group/task_0', 'task_0'])
def test_a_registry_json_in_a_gyms_folder_is_the_gyms_own(
    registry_cache: Path, place: str, files: tuple[str, ...], own: str
) -> None:
    library, gym = registry.list_environments(), registry_cache / place
    write_files(gym, (*files, 'files/registry.json'))
    (gym / 'registry.json').write_text(own)
    (gym / 'files' / 'registry.json').write_text('[{"id": "inner", "path": "inner/task"}]')

    assert registry.list_environments() == library


def test_a_set_whose_folder_holds_a_task_too_is_still_read(registry_cache: Path) -> None:
    benchmark(registry_cache, 'bench', 1)
    write_files(registry_cache / 'bench', GYM_FILES[0])

    assert registry.list_environments()[-1]['path'] == 'environments/bench/task_0'


def test_a_registry_is_a_file_in_a_folder_that_is_no_link(
    registry_cache: Path, tmp_path: Path
) -> None:
    library = registry.list_environments()
    benchmark(registry_cache, 'bench', 1)
    (registry_cache / 'folder' / 'registry.json').mkdir(parents=True)
    (registry_cache / 'broken').mkdir()
    (registry_cache / 'broken' / 'registry.json').symlink_to(tmp_path / 'nowhere.json')
    benchmark(tmp_path, 'elsewhere', 1)
    (registry_cache / 'linked').symlink_to(tmp_path / 'elsewhere')

    listed = registry.list_environments()

    assert [entry['path'] for entry in listed[len(library) :]] == ['environments/bench/task_0']


def test_of_several_broken_registries_the_first_is_named(registry_cache: Path) -> None:
    for name in 'qwertyuiopasdfghjklzxcvbnm':  # a disk lists its folders in any order
        (registry_cache / name).mkdir()
        (registry_cache / name / 'registry.json').write_text('{not json')

    with pytest.raises(DeepGymError, match=f'Failed to parse registry {registry_cache}/a/'):
        registry.list_environments()


def test_a_folder_two_entries_load_stands_for_the_first(registry_cache: Path) -> None:
    first, second, third = benchmark(registry_cache, 'bench', 3)
    registry.register_benchmark('again', [first, second], {})  # its entries come before bench's

    found = registry.entries_among([str(second), 'bench/task_0', 'bench/task_2', 'todo_list'])

    assert {name: entry['path'] for name, entry in found.items()} == {
        str(second): 'again/task_1',
        'bench/task_0': 'again/task_0',
        'bench/task_2': 'environments/bench/task_2',
        'todo_list': registry.registered_entry('todo_list')['path'],
    }
    assert registry.registered_entry('task_0')['path'] == 'again/task_0'


def test_an_entry_that_loads_no_folder_is_passed_over(registry_cache: Path) -> None:
    gone, _ = benchmark(registry_cache, 'bench', 2)
    shutil.rmtree(gone)
    (registry_cache / 'a').mkdir()
    odd = [{'id': 'none'}, {'id': 'empty', 'path': ''}, {'id': 'number', 'path': 7}]
    (registry_cache / 'a' / 'registry.json').write_text(json.dumps(odd))

    names = ['none', 'empty', 'number', 'task_0', 'task_1']
    assert list(registry.entries_among(names)) == ['task_1']


def test_a_registered_copy_of_a_starter_example_is_a_gym_of_its_own(
    registry_cache: Path, tmp_path: Path
) -> None:
    copy = shutil.copytree(ENVS_DIR / 'coin_change', tmp_path / 'shop')
    names = ['local/shop', str(copy)]
    before = registry.examples_among(names)
    registry.register_benchmark('local', [copy], {})

    found = registry.entries_among(names)

    assert before == {str(copy)}  # no entry loads it yet, and its metadata.json is the example's
    assert {name: entry['path'] for name, entry in found.items()} == dict.fromkeys(
        names, 'local/shop'
    )


def test_a_sets_name_stands_for_its_first_gym(registry_cache: Path) -> None:
    benchmark(registry_cache, 'bench', 2)

    found = registry.entries_among(['bench', 'BENCH'])

    assert {entry['path'] for entry in found.values()} == {'environments/bench/task_0'}
    assert len(found) == 2


def test_a_name_is_looked_for_in_each_place_in_turn(registry_cache: Path) -> None:
    name = 'environments/pack/gym'
    places = [
        registry_cache / name,
        registry_cache.parent / name,
        registry_cache / 'pack' / 'gym',
        registry_cache / 'a' / name,
        registry_cache / 'b' / name,
        registry_cache / 'a' / 'environments_pack_gym',
    ]
    for place in places:
        place.mkdir(parents=True)

    found = []
    while (folder := registry._find_env_dir(name)) is not None:
        found.append(folder)
        folder.rmdir()

    assert found == places


def test_the_deepgym_folder_comes_after_the_library_but_before_its_folders_below(
    registry_cache: Path,
) -> None:
    for name in ('coin_change', 'signup_form'):
        (registry_cache / name).mkdir()

    assert registry._find_env_dir('coin_change') == ENVS_DIR / 'coin_change'
    assert registry._find_env_dir('signup_form') == registry_cache / 'signup_form'
    (registry_cache / 'signup_form').rmdir()
    assert registry._find_env_dir('signup_form') == ENVS_DIR / 'computer_use' / 'signup_form'


def test_a_gyms_folder_may_be_in_a_linked_set_and_is_never_a_file(
    registry_cache: Path, tmp_path: Path
) -> None:
    (tmp_path / 'pack' / 'ledger').mkdir(parents=True)
    (registry_cache / 'pack').symlink_to(tmp_path / 'pack')
    (registry_cache / 'ledger').write_text('a file of that name\n')

    assert registry._find_env_dir('ledger') == registry_cache / 'pack' / 'ledger'


def test_the_disk_says_whether_a_name_in_another_letter_case_is_the_folder(
    registry_cache: Path,
) -> None:
    (registry_cache / 'pack' / 'Ledger').mkdir(parents=True)
    same = (registry_cache / 'pack' / 'ledger').is_dir()

    assert (registry._find_env_dir('ledger') is not None) == same


def test_a_path_from_the_root_is_looked_for_there_alone(registry_cache: Path) -> None:
    benchmark(registry_cache, 'bench', 1)

    assert registry._find_env_dir('/task_0') is None


@pytest.mark.parametrize(
    'name', ['*', 'task_?', 'task_[0]', 'x' * 300], ids=['star', 'question', 'brackets', 'long']
)
def test_a_name_no_folder_can_have_or_that_reads_as_a_pattern_is_no_gyms(
    registry_cache: Path, name: str
) -> None:
    benchmark(registry_cache, 'bench', 1)

    assert registry.entries_among([name]) == {}
