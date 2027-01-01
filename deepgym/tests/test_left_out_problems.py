"""A problem that the import of its benchmark leaves out: who asks for it by name is told why."""

from __future__ import annotations

from pathlib import Path

import pytest

from deepgym.registry import (
    UnknownEnvironmentError,
    left_out,
    load_environment,
    set_entries,
    write_registry,
)

NAME = 'mbpp/MBPP_367'
TASK = 'Write a function.\n'


@pytest.fixture(autouse=True)
def imported(registry_cache: Path) -> Path:
    """MBPP as its import leaves it, with one gym."""
    _gym(registry_cache / 'mbpp/MBPP_11')
    _register(registry_cache, 'MBPP_11')
    return registry_cache


def _gym(folder: Path) -> None:
    folder.mkdir(parents=True)
    (folder / 'task.md').write_text(TASK)
    (folder / 'verifier.py').write_text('def verify(path, cases):\n    return 1.0\n')


def _register(cache: Path, *gyms: str) -> None:
    entries = [{'id': gym, 'benchmark': 'mbpp', 'path': f'environments/mbpp/{gym}'} for gym in gyms]
    write_registry(cache / 'mbpp/registry.json', entries)


@pytest.mark.parametrize(
    'name',
    [NAME, 'mbpp/mbpp_367', 'MBPP_367', 'mbpp/367', 'mbpp\\MBPP_367', f'environments/{NAME}'],
)
def test_it_is_said_by_each_name_that_an_imported_problem_has(name: str) -> None:
    assert load_environment(name.replace('367', '11')).task == TASK

    with pytest.raises(UnknownEnvironmentError) as raised:
        load_environment(name)

    assert str(raised.value) == left_out(NAME)
    assert str(raised.value).startswith('MBPP_367 is left out of the import of MBPP: ')


@pytest.mark.parametrize('name', ['mbpp/MBPP_12', '367', 'local/MBPP_367', 'mbpp_plus/Mbpp_367'])
def test_any_other_name_is_only_not_found(name: str) -> None:
    with pytest.raises(UnknownEnvironmentError, match=f"^Environment '{name}' not found"):
        load_environment(name)


def test_an_earlier_import_keeps_it(imported: Path) -> None:
    """Also once the import ran again: then it is no more in the set, and its folder is there."""
    _gym(imported / NAME)
    _register(imported, 'MBPP_11', 'MBPP_367')
    assert load_environment(NAME).verifier_path == imported / NAME / 'verifier.py'
    assert len(set_entries('mbpp')) == 2

    _register(imported, 'MBPP_11')
    assert load_environment(NAME).verifier_path == imported / NAME / 'verifier.py'
    assert len(set_entries('mbpp')) == 1
