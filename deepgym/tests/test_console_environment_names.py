"""An environment's ``recorded_names``: every name a run, a job or a trace uses for one gym."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym import registry
from tests.console_client import make_client
from tests.test_console import _judged, _write_multi_turn_env


@pytest.fixture()
def client(tmp_path: Path, registry_cache: Path) -> TestClient:
    """A console whose registry cache is a temp folder."""
    return make_client(tmp_path)


def _recorded_names(client: TestClient) -> dict[str, list[str]]:
    """The names each listed environment says records use for it, by id."""
    return {env['id']: env['recorded_names'] for env in client.get('/api/environments').json()}


def test_an_environment_lists_the_names_records_use_for_it(
    client: TestClient, tmp_path: Path
) -> None:
    nested = 'cyber/cve_2021_44228_log_triage'
    for ran in (nested, 'todo_list'):  # a run lists a library gym (tests/test_console_yours.py)
        _judged(tmp_path / 'console.db', ran, 1)

    listed = _recorded_names(client)
    detail = client.get(f'/api/environments/{nested}').json()

    # A run or a job names an environment by its id, a trace by the name it loads with.
    assert listed[nested] == [nested, registry.load_environment(nested).name]
    assert listed['todo_list'] == ['todo_list']  # its id is its folder
    assert detail['recorded_names'] == listed[nested]


@pytest.mark.parametrize(
    ('env_id', 'other'),
    [
        ('cyber/web_path_traversal_toy', 'web_path_traversal_toy'),
        ('cyber/web_path_traversal_toy', 'cyber_web_path_traversal_toy'),
        ('signup_form', 'computer_use/signup_form'),
    ],
    ids=['its folder', 'its underscore form', 'the path of its folder'],
)
def test_detail_under_another_name_is_the_same_environment(
    client: TestClient, env_id: str, other: str
) -> None:
    by_id = client.get(f'/api/environments/{env_id}').json()

    # One gym, one row, under every name the loader takes for it.
    assert client.get(f'/api/environments/{other}').json() == by_id


def test_detail_under_the_stored_path_is_the_same_environment(
    client: TestClient, tmp_path: Path
) -> None:
    _write_multi_turn_env(tmp_path / 'fix_runs')
    registry.register_benchmark('mt', [tmp_path / 'fix_runs'], {'type': 'multi-turn'})

    by_id = client.get('/api/environments/mt/fix_runs').json()

    assert by_id['id'] == 'mt/fix_runs'
    assert client.get('/api/environments/environments/mt/fix_runs').json() == by_id


def test_an_environment_no_entry_names_lists_its_folder_too(
    client: TestClient, registry_cache: Path
) -> None:
    _write_multi_turn_env(registry_cache / 'bench' / 'fix_runs')

    detail = client.get('/api/environments/bench/fix_runs').json()

    assert (detail['id'], detail['recorded_names']) == (
        'bench/fix_runs',
        ['bench/fix_runs', 'fix_runs'],
    )


def test_a_folder_two_environments_share_names_neither(client: TestClient, tmp_path: Path) -> None:
    for benchmark in ('first', 'second'):
        env_dir = tmp_path / benchmark / 'same_task'
        env_dir.mkdir(parents=True)
        registry.register_benchmark(benchmark, [env_dir], {})

    listed = _recorded_names(client)

    # A trace named same_task could be either, so the name stands for neither.
    assert listed['first/same_task'] == ['first/same_task']
    assert listed['second/same_task'] == ['second/same_task']


def test_a_folder_that_is_another_id_names_that_one(client: TestClient, tmp_path: Path) -> None:
    env_dir = tmp_path / 'other' / 'todo_list'
    env_dir.mkdir(parents=True)
    registry.register_benchmark('other', [env_dir], {})
    _judged(tmp_path / 'console.db', 'todo_list', 1)  # which lists the library's todo_list

    listed = _recorded_names(client)

    # An id always names its own environment, so a record that says todo_list is read
    # as the one with that id.
    assert listed['todo_list'] == ['todo_list']
    assert listed['other/todo_list'] == ['other/todo_list']
