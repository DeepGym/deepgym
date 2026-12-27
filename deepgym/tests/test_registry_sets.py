"""No set of gyms in the DeepGym folder disappears behind a task file: its registry is read, or
an error names it."""

import json
import os
from pathlib import Path

import pytest

from deepgym import registry
from deepgym.exceptions import DeepGymError
from tests.test_registry_lookups import GYM_FILES, benchmark, write_files


def _copied(library: list[dict]) -> list[str]:
    """The paths of the entries listed after those of *library*."""
    return [entry['path'] for entry in registry.list_environments()[len(library) :]]


@pytest.mark.parametrize(
    'files',
    [
        ('task.md', 'task.toml'),
        ('verifier.py', 'test_patch.diff'),
        ('task.toml', 'instruction.md'),
        ('task.toml', 'tests/test.sh'),
        ('instruction.md', 'tests/test.sh'),
    ],
    ids='+'.join,
)
def test_a_folder_that_is_no_whole_gym_hides_no_set_below_it(
    registry_cache: Path, files: tuple[str, ...]
) -> None:
    library = registry.list_environments()
    benchmark(registry_cache, 'team/deep', 1)
    write_files(registry_cache / 'team', files)

    assert _copied(library) == ['environments/team/deep/task_0']


def test_a_gyms_files_in_the_deepgym_folder_itself_hide_no_set(registry_cache: Path) -> None:
    library = registry.list_environments()
    benchmark(registry_cache, 'bench', 1)
    write_files(registry_cache, GYM_FILES[0])

    assert _copied(library) == ['environments/bench/task_0']


@pytest.mark.parametrize('files', GYM_FILES, ids='+'.join)
def test_a_broken_registry_beside_a_gyms_files_is_named(
    registry_cache: Path, files: tuple[str, ...]
) -> None:
    benchmark(registry_cache, 'bench', 1)
    write_files(registry_cache / 'bench', files)
    file = registry_cache / 'bench' / 'registry.json'
    file.write_text('[{"id": "task_0", "path": ')

    with pytest.raises(DeepGymError, match=f'The registry {file} is not valid JSON: Expecting'):
        registry.list_environments()


@pytest.mark.skipif(os.geteuid() == 0, reason='root reads any file')
def test_an_unreadable_registry_beside_a_gyms_files_is_named(registry_cache: Path) -> None:
    benchmark(registry_cache, 'bench', 1)
    write_files(registry_cache / 'bench', GYM_FILES[0])
    file = registry_cache / 'bench' / 'registry.json'
    file.chmod(0)

    with pytest.raises(DeepGymError, match=f"The registry {file} can't be read: Permission den"):
        registry.list_environments()


def test_a_registry_that_is_not_utf_8_is_named_as_no_valid_json(registry_cache: Path) -> None:
    file = registry_cache / 'registry.json'
    file.write_bytes('[{"id": "café", "path": "bench/café"}]'.encode('latin-1'))

    with pytest.raises(DeepGymError, match=f"{file} is not valid JSON: 'utf-8' codec can't decode"):
        registry.list_environments()


def test_a_registry_that_vanishes_before_it_is_read_takes_its_gyms_with_it(
    registry_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # As `deepgym register --remove` in a second process deletes one between the two.
    library = registry.list_environments()
    benchmark(registry_cache, 'bench', 1)
    file, read = registry_cache / 'bench' / 'registry.json', Path.read_text

    def vanishing(path: Path, **kwargs: str) -> str:
        if path == file:
            path.unlink()
        return read(path, **kwargs)

    monkeypatch.setattr(Path, 'read_text', vanishing)

    assert registry.list_environments() == library


def test_an_entry_is_of_the_benchmark_it_names_or_its_folders(registry_cache: Path) -> None:
    named = {'id': 'a', 'path': 'Bench/a', 'benchmark': 'Other'}
    (registry_cache / 'Bench').mkdir()
    file = registry_cache / 'Bench' / 'registry.json'
    file.write_text(json.dumps([named, 7, {'id': 'b', 'path': 'Bench/b'}]))  # 7 is no entry

    listed = registry.list_environments()[-2:]

    assert listed == [named, {'id': 'b', 'path': 'Bench/b', 'benchmark': 'bench'}]


def test_a_registry_that_does_not_read_hides_no_other(registry_cache: Path) -> None:
    for name in ('bench', 'zeta'):
        benchmark(registry_cache, name, 1)
    (registry_cache / 'bench' / 'registry.json').write_text('')
    names = ['bench/task_0', 'zeta/task_0', 'coin_change']

    assert registry.entries_among(names).keys() == {'zeta/task_0', 'coin_change'}
    assert registry.examples_among(names) == {'coin_change'}


def test_json_that_is_no_registry_is_named_where_no_gyms_files_are(registry_cache: Path) -> None:
    file = registry_cache / 'bench' / 'registry.json'
    file.parent.mkdir()
    file.write_text('{"packages": []}')

    with pytest.raises(DeepGymError, match=f'The registry {file} holds no list of environments.'):
        registry.list_environments()


def test_a_sets_registry_may_be_a_link_to_a_file(registry_cache: Path, tmp_path: Path) -> None:
    library = registry.list_environments()
    benchmark(registry_cache, 'bench', 1)
    file = registry_cache / 'bench' / 'registry.json'
    file.symlink_to(file.rename(tmp_path / 'kept.json'))

    assert _copied(library) == ['environments/bench/task_0']


def test_every_gym_of_every_set_is_found(registry_cache: Path) -> None:
    library = registry.list_environments()
    for number in range(8):
        benchmark(registry_cache, f'set_{number}', 8)
    names = [f'set_{number}/task_{gym}' for number in range(8) for gym in range(8)]

    assert _copied(library) == [f'environments/{name}' for name in names]
    assert registry.entries_among(names).keys() == set(names)


def test_a_path_that_climbs_is_followed_in_the_library_first(registry_cache: Path) -> None:
    benchmark(registry_cache, 'bench', 1)
    odd = [{'id': 'odd', 'path': 'bench/../bench/task_0'}]
    (registry_cache / 'registry.json').write_text(json.dumps(odd))
    (registry_cache / 'signup_form').mkdir()

    assert registry.entries_among(['odd']) == {'odd': odd[0]}
    # The library has it in a folder below, and asks there before the DeepGym folder.
    found = registry._find_env_dir('signup_form/../signup_form')
    assert found.resolve() == registry._get_builtin_envs_path() / 'computer_use' / 'signup_form'


@pytest.mark.parametrize('name', ['bench', 'other', 'envs'])
def test_a_set_is_never_named_in_part(registry_cache: Path, name: str) -> None:
    """A registry.json that does not read may list more of a set, or all of it."""
    benchmark(registry_cache, 'bench', 2)
    benchmark(registry_cache, 'other', 1)
    assert len(registry.set_entries('bench')) == 2
    file = registry_cache / 'other' / 'registry.json'
    file.write_text('{')

    with pytest.raises(DeepGymError, match=f'The registry {file} is not valid JSON'):
        registry.set_entries(name)


@pytest.mark.parametrize('name', ['fizzbuzz', 'bench/task_1', 'other/task_0', 'nowhere'])
def test_a_name_of_no_set_needs_no_registry_but_its_own(registry_cache: Path, name: str) -> None:
    benchmark(registry_cache, 'bench', 2)
    benchmark(registry_cache, 'other', 1)
    (registry_cache / 'other' / 'registry.json').write_text('{')

    assert registry.set_entries(name) == []
