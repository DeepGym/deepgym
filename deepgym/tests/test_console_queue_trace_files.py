"""Tests for a review queue item's content on a trace the trace files hold."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from httpx import Response

from deepgym.console import record_episode
from deepgym.traces import write_trace
from tests.console_client import make_client
from tests.test_console_queues import GRADE_KEYS, _keys
from tests.trace_samples import BAD_STEP, graded_trace


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    return make_client(tmp_path)


def _trace_content(client: TestClient, trace_id: str) -> Response:
    """Ask, as ana who holds it, for the content of a one-item queue on trace *trace_id*."""
    queue_id = client.post('/api/queues', json={'name': 'q'}).json()['id']
    (item,) = client.post(
        f'/api/queues/{queue_id}/items', json=[{'target': {'kind': 'trace', 'id': trace_id}}]
    ).json()
    client.post(f'/api/queues/{queue_id}/next', json={'reviewer': 'ana'})
    url = f'/api/queues/{queue_id}/items/{item["id"]}/content'
    return client.get(url, params={'reviewer': 'ana'})


def test_content_of_a_trace_only_a_trace_file_holds(client: TestClient, tmp_path: Path) -> None:
    trace = graded_trace()
    write_trace(trace, tmp_path / 'traces' / 'trace.jsonl')

    response = _trace_content(client, trace.trace_id)

    assert response.status_code == 200
    content = response.json()
    assert (content['task'], [step['index'] for step in content['steps']]) == (
        trace.task,
        [1, 2, 3],
    )
    assert _keys(content) & GRADE_KEYS == set()


def test_content_is_the_copy_of_a_trace_that_got_furthest(
    client: TestClient, tmp_path: Path
) -> None:
    trace = graded_trace()
    cut_short = {'steps': trace.steps[:1], 'result': None, 'finished_at': None}
    record_episode(trace.model_copy(update=cut_short), db_path=tmp_path / 'console.db')
    write_trace(trace, tmp_path / 'traces' / 'trace.jsonl')

    response = _trace_content(client, trace.trace_id)

    assert [step['index'] for step in response.json()['steps']] == [1, 2, 3]


def test_content_of_a_trace_whose_console_and_file_copies_disagree_is_409(
    client: TestClient, tmp_path: Path
) -> None:
    trace = graded_trace()
    record_episode(trace, db_path=tmp_path / 'console.db')
    write_trace(trace.model_copy(update={'task': 'Another task'}), tmp_path / 'traces' / 't.jsonl')

    response = _trace_content(client, trace.trace_id)

    assert response.status_code == 409
    assert response.json() == client.get(f'/api/traces/{trace.trace_id}').json()


def test_content_of_a_trace_file_that_does_not_read_in_full_is_the_fixed_500(
    client: TestClient, tmp_path: Path
) -> None:
    trace = graded_trace()
    path = write_trace(trace, tmp_path / 'traces' / 'trace.jsonl')
    with path.open('a', encoding='utf-8') as file:
        file.write(BAD_STEP)

    response = _trace_content(client, trace.trace_id)

    assert (response.status_code, response.json()) == (
        500,
        {'detail': "The console can't read this item's stored recording"},
    )
