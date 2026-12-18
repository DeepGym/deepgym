"""Tests for the console's attempts API: its filters, counts, sorting and paging."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym.console import record_episode
from deepgym.console.security import TOKEN_HEADER
from tests.console_client import make_client
from tests.test_console_attempts import _rows
from tests.test_console_tasksets import LOG
from tests.test_console_traces import _corrupt
from tests.test_dataset import _trace


@pytest.fixture()
def db(tmp_path: Path) -> Path:
    return tmp_path / 'console.db'


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    return make_client(tmp_path)


@pytest.fixture()
def rows(client: TestClient, db: Path) -> dict[str, str]:
    return _rows(db)


def _listed(client: TestClient, rows: dict[str, str], **params: object) -> list[str]:
    """The names of the rows ``/api/attempts`` lists for *params*, in its order."""
    names = {row_id: name for name, row_id in rows.items()}
    listed = client.get('/api/attempts', params=params).json()['attempts']
    return [names[row['id']] for row in listed]


def test_kind_keeps_the_chosen_solvers(client: TestClient, rows: dict[str, str]) -> None:
    assert _listed(client, rows, kind='model') == ['t3', 't2', 't1']
    assert _listed(client, rows, kind='pasted') == ['pasted']
    assert _listed(client, rows, kind=['reference', 'pasted']) == [
        'queued',
        'pasted',
        'reference',
    ]


def test_counts_are_per_kind_whatever_kind_is_asked(
    client: TestClient, rows: dict[str, str]
) -> None:
    every = client.get('/api/attempts').json()
    models = client.get('/api/attempts', params={'kind': 'model'}).json()
    one_gym = client.get('/api/attempts', params={'kind': 'pasted', 'environment': 'other'}).json()

    assert every['counts'] == {'model': 3, 'reference': 2, 'pasted': 1}
    assert (models['counts'], models['total']) == (every['counts'], 3)
    # The other filters do count: a chip shows what it would list.
    assert (one_gym['counts'], one_gym['total']) == ({'model': 1, 'reference': 0, 'pasted': 0}, 0)


def test_filters_keep_the_rows_with_any_of_their_values(
    client: TestClient, rows: dict[str, str]
) -> None:
    assert _listed(client, rows, environment=LOG) == ['queued', 'pasted', 'reference']
    assert _listed(client, rows, environment=['other', LOG], verdict='pass') == [
        'reference',
        't2',
    ]
    assert _listed(client, rows, agent='coder') == ['t2']
    assert _listed(client, rows, model=['m1', 'm2']) == ['t3', 't2', 't1']
    assert _listed(client, rows, verdict='no_verdict') == ['queued', 'pasted', 't3']
    assert _listed(client, rows, group_id=rows['group']) == ['queued', 'pasted', 'reference']
    assert _listed(client, rows, group_id='no-such-group') == []


def test_status_and_provider_keep_the_rows_with_any_of_their_values(
    client: TestClient, rows: dict[str, str], db: Path
) -> None:
    remote = _trace('t4', 'd', started=7)
    provenance = remote.provenance.model_copy(update={'provider': 'daytona'})
    record_episode(remote.model_copy(update={'provenance': provenance}), db_path=db)
    rows['t4'] = 'trace:t4'

    assert _listed(client, rows, status='failed') == ['pasted']
    assert _listed(client, rows, status=['queued', 'failed']) == ['queued', 'pasted']
    assert _listed(client, rows, status='incomplete') == []
    assert _listed(client, rows, provider='daytona') == ['t4']
    # Traces and solution runs alike: every other row ran locally.
    assert _listed(client, rows, provider='local', status='completed') == [
        't3',
        'reference',
        't2',
        't1',
    ]


def test_facets_cover_every_attempt_whatever_the_filters(
    client: TestClient, rows: dict[str, str]
) -> None:
    body = client.get('/api/attempts', params={'kind': 'pasted', 'model': 'm2'}).json()

    assert body['total'] == 0
    assert body['facets'] == {
        'environments': [LOG, 'other', 'write_notes'],
        'agents': ['coder', 'react-shell'],
        'models': ['m1', 'm2'],
        'verdicts': {'pass': 3, 'fail': 0, 'no_verdict': 3},
    }


def test_sorts_before_it_cuts_the_page(client: TestClient, rows: dict[str, str]) -> None:
    assert _listed(client, rows, sort='oldest', limit=2) == ['t1', 't2']
    assert _listed(client, rows, sort='oldest', offset=4) == ['pasted', 'queued']
    # Rows without the number ranked on come last, newest first: a run has no steps.
    assert _listed(client, rows, sort='steps')[3:] == ['queued', 'pasted', 'reference']
    assert _listed(client, rows, sort='score-high') == [
        'reference',
        't2',
        't1',
        'queued',
        'pasted',
        't3',
    ]
    assert _listed(client, rows, sort='oldest', offset=1, limit=2) == ['t2', 'reference']
    assert client.get('/api/attempts', params={'offset': 1, 'limit': 2}).json()['total'] == 6


@pytest.mark.parametrize(
    'params',
    [
        {'kind': 'robot'},
        {'verdict': 'maybe'},
        {'sort': 'best'},
        {'offset': -1},
        {'limit': 0},
        {'status': 'finished'},
        {'group_id': ['a', 'b']},
        {'sort': ['newest', 'oldest']},
    ],
    ids=lambda params: next(iter(params)) + '=' + str(next(iter(params.values()))),
)
def test_a_query_it_does_not_know_is_refused(client: TestClient, params: dict[str, object]) -> None:
    assert client.get('/api/attempts', params=params).status_code == 422


def test_a_stored_trace_left_out_is_reported_as_on_the_trace_list(
    client: TestClient, db: Path, tmp_path: Path
) -> None:
    record_episode(_trace('t1', 'a', started=1), db_path=db)
    episode_id = _corrupt(db, _trace('t2', 'b', started=2), 'not json')
    disagreeing = _trace('t3', 'c', started=3)
    record_episode(disagreeing, db_path=db)
    record_episode(disagreeing.model_copy(update={'task': 'Another task'}), db_path=db)
    (tmp_path / 'traces').mkdir(exist_ok=True)
    broken = json.dumps({'event': 'start', 'trace_id': 'x'}) + '\n'
    (tmp_path / 'traces' / 'broken.jsonl').write_text(broken)

    attempts = client.get('/api/attempts').json()
    traces = client.get('/api/traces').json()

    assert [row['id'] for row in attempts['attempts']] == ['trace:t1']
    assert [conflict['trace_id'] for conflict in attempts['conflicts']] == ['t3']
    assert attempts['unreadable'] == [episode_id]
    assert attempts['unreadable_files'] == 1
    for problems in ('conflicts', 'unreadable', 'unreadable_files'):
        assert attempts[problems] == traces[problems]


def test_an_empty_console_lists_nothing(client: TestClient) -> None:
    assert client.get('/api/attempts').json() == {
        'attempts': [],
        'total': 0,
        'counts': {'model': 0, 'reference': 0, 'pasted': 0},
        'facets': {
            'environments': [],
            'agents': [],
            'models': [],
            'verdicts': {'pass': 0, 'fail': 0, 'no_verdict': 0},
        },
        'conflicts': [],
        'unreadable': [],
        'unreadable_files': 0,
    }


def test_attempts_need_the_launch_token(client: TestClient) -> None:
    refused = client.get('/api/attempts', headers={TOKEN_HEADER: 'wrong'})

    assert refused.status_code == 403
