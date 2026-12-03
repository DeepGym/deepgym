"""The title of a trace's row: its gym's name, else its console episode's, else its own."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym import registry
from deepgym.console import record_episode
from deepgym.traces import write_trace
from tests.console_client import make_client
from tests.test_dataset import _trace

RAMP = '4de54231'
"""The gym's folder: the name a trace of it records."""


@pytest.fixture()
def client(tmp_path: Path, registry_cache: Path) -> TestClient:
    for benchmark, folder, title in [
        ('osworld', RAMP, 'Fill a ramp'),
        ('first', 'shared', 'First'),
        ('second', 'shared', 'Second'),
    ]:
        env_dir = tmp_path / benchmark / folder
        env_dir.mkdir(parents=True)
        registry.register_benchmark(benchmark, [env_dir], {'name': title})
    return make_client(tmp_path)


@pytest.fixture()
def db(tmp_path: Path) -> Path:
    return tmp_path / 'console.db'


def _titles(client: TestClient) -> dict[str, str]:
    """Each listed trace's title, by trace id, checked against its detail's."""
    rows = client.get('/api/traces').json()['traces']
    titles = {row['trace_id']: row['title'] for row in rows}
    for trace_id, title in titles.items():
        assert client.get(f'/api/traces/{trace_id}').json()['title'] == title
    return titles


def test_a_trace_of_a_registered_gym_has_its_name(
    client: TestClient, db: Path, tmp_path: Path
) -> None:
    record_episode(_trace('folder', env_name=RAMP), db_path=db)
    record_episode(_trace('id', env_name=f'osworld/{RAMP}'), db_path=db)
    record_episode(_trace('labelled', env_name=RAMP), environment='Ramp run', db_path=db)
    write_trace(_trace('file', env_name=RAMP), tmp_path / 'traces' / 'file.jsonl')

    # The gym's name wins over the name its console episode was given.
    assert _titles(client) == dict.fromkeys(['folder', 'id', 'labelled', 'file'], 'Fill a ramp')


def test_a_trace_no_gym_has_takes_its_last_console_episodes_name(
    client: TestClient, db: Path
) -> None:
    recorded = _trace('form', env_name='3c9a1e70-5f1d')
    record_episode(recorded, environment='Sign up', db_path=db)
    record_episode(recorded, environment='Fill the sign-up form', db_path=db)

    assert _titles(client) == {'form': 'Fill the sign-up form'}


def test_otherwise_a_trace_has_its_recorded_name(
    client: TestClient, db: Path, tmp_path: Path
) -> None:
    record_episode(_trace('stored', env_name='3c9a1e70-5f1d'), db_path=db)
    write_trace(_trace('file', env_name='9b2f60aa-77c0'), tmp_path / 'traces' / 'file.jsonl')
    # Two gyms have this folder, so a trace of it could be of either: its name is not theirs.
    record_episode(_trace('either', env_name='shared'), db_path=db)

    assert _titles(client) == {
        'stored': '3c9a1e70-5f1d',
        'file': '9b2f60aa-77c0',
        'either': 'shared',
    }
