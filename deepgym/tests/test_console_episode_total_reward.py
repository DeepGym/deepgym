"""Tests for the total reward of an episode no step verifier graded."""

import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym.console import record_episode
from deepgym.traces import Trace
from tests.console_client import make_client
from tests.test_console_episodes import _holding_nan, _judged, _trajectory, _unverified
from tests.trace_samples import graded_trace, imported_trace


@pytest.fixture()
def db(tmp_path: Path) -> Path:
    return tmp_path / 'console.db'


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    return make_client(tmp_path)


def _totals(client: TestClient, episode_id: str) -> list[float | None]:
    """The episode's total reward, as the list returns it and as its own route does."""
    listed = {episode['id']: episode for episode in client.get('/api/episodes').json()['episodes']}
    detail = client.get(f'/api/episodes/{episode_id}').json()
    return [listed[episode_id]['total_reward'], detail['total_reward']]


@pytest.mark.parametrize(
    ('trace', 'total'),
    [(_unverified(), None), (graded_trace(), 1.0), (imported_trace(), 1.0)],
    ids=['unverified', 'graded', 'imported'],
)
def test_a_trace_has_a_total_reward_only_where_a_step_verifier_graded_it(
    client: TestClient, db: Path, trace: Trace, total: float | None
) -> None:
    # Without a step verifier the trajectory's total is the sum of the session's placeholders.
    assert trace.to_trajectory().total_reward == (total or 0.0)

    episode_id = record_episode(trace, db_path=db)

    assert _totals(client, episode_id) == [total, total]


@pytest.mark.parametrize(
    ('step_verified', 'total'),
    [
        (False, None),  # the sum of the session's placeholders is no reward
        (True, 0.5),
        (None, 0.5),  # built by hand or by an older deepgym: as recorded
    ],
)
def test_a_trajectory_has_a_total_reward_unless_it_says_no_step_verifier_graded_it(
    client: TestClient, step_verified: bool | None, total: float | None
) -> None:
    trajectory = _trajectory().model_copy(update={'step_verified': step_verified})

    created = client.post('/api/episodes', json=_judged(trajectory)).json()

    assert [created['total_reward'], *_totals(client, created['id'])] == [total] * 3


def test_old_database_learns_from_stored_traces_which_episodes_have_no_total_reward(
    tmp_path: Path, db: Path
) -> None:
    """An older deepgym stored 0.0 as the total reward of a trace no step verifier graded."""
    with sqlite3.connect(db) as conn:
        conn.execute(
            'CREATE TABLE episodes (id TEXT PRIMARY KEY, environment TEXT NOT NULL, '
            'steps INTEGER NOT NULL, total_reward REAL NOT NULL, score REAL, passed INTEGER, '
            'frames TEXT NOT NULL, result TEXT, created_at TEXT NOT NULL, trace TEXT, '
            'has_verdict INTEGER, error_type TEXT)'
        )
        # Each with a verdict, so the UI shows it.
        conn.executemany(
            'INSERT INTO episodes (id, environment, steps, total_reward, frames, created_at, '
            "trace, score, passed, has_verdict) VALUES (?, 'e', 2, ?, '[]', ?, ?, 1.0, 1, 1)",
            [
                ('unverified', 0.0, 't6', _unverified().model_dump_json()),
                ('graded', 1.0, 't5', graded_trace().model_dump_json()),
                ('broken_json', 0.0, 't4', '{"trace_id": "unverified"'),
                ('not_a_trace', 0.0, 't3', '{"trace_id": 1}'),
                ('nan', 0.0, 't2', _holding_nan(_unverified())),
                ('bare', 0.0, 't1', None),
            ],
        )
    conn.close()

    client = make_client(tmp_path)

    listed = client.get('/api/episodes').json()['episodes']
    assert [(episode['id'], episode['total_reward']) for episode in listed] == [
        ('unverified', None),
        ('graded', 1.0),
        # No trace the console reads says whether a step verifier graded these: kept as stored.
        ('broken_json', 0.0),
        ('not_a_trace', 0.0),
        ('nan', 0.0),
        ('bare', 0.0),
    ]
    assert client.get('/api/episodes/unverified').json()['total_reward'] is None
