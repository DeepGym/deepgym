"""An episode posted to ``POST /api/episodes`` is stored redacted as ``record_episode`` stores
one, so no read of it shows a secret, and one that redacting or storing fails on is refused,
not stored, as is a trace ``record_episode`` can't redact. Every key here is fake."""

import base64
import json
import sqlite3
from pathlib import Path

import pytest

from deepgym.console import record_episode
from deepgym.models import Action, Observation, RunResult, Trajectory
from deepgym.redaction import MARK
from tests.agents.test_cli_found_when_hidden import GITHUB
from tests.agents.test_trace_redaction import KEY
from tests.console_client import make_client
from tests.test_console_episodes import PNG, _result
from tests.test_redacted_traces import PASSWORD, REVEALED
from tests.test_redaction_glued import AWS
from tests.trace_samples import graded_trace

SECRETS = (KEY, PASSWORD, AWS, GITHUB)
"""A token found by its prefix, the value of a ``NAME=value`` line, and a key with a token glued
to it, found only once the key is hidden."""


def _episode() -> dict[str, object]:
    """A posted episode holding each secret in observations, metadata and its result."""
    trajectory = Trajectory(
        steps=[
            (
                Observation(content=REVEALED, step=0, screenshot=base64.b64encode(PNG).decode()),
                Action(action_type='bash', content='cat .env'),
            ),
            (
                Observation(content=f'creds {AWS}{GITHUB}', step=1, metadata={'note': KEY}),
                Action(action_type='done'),
            ),
        ],
        final_observation=Observation(content=f'Connected with {PASSWORD}.', step=2, done=True),
    )
    # No verdict, so the list shows its error type.
    result = _result(
        score=0.0, passed=False, output=f'used {KEY}', stderr=REVEALED, exit_code=1,
        error_type=GITHUB,
    )  # fmt: skip
    return {
        'environment': 'signup_form',
        'trajectory': trajectory.model_dump(mode='json'),
        'result': result.model_dump(mode='json'),
    }


def test_a_posted_episode_is_stored_and_read_as_record_episode_stores_it(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    body = _episode()

    posted = client.post('/api/episodes', json=body)

    assert posted.status_code == 201
    episode = posted.json()['id']
    reads = {
        'answer': posted.text,
        'detail': client.get(f'/api/episodes/{episode}').text,
        'list': client.get('/api/episodes').text,
    }
    assert {where: [s for s in SECRETS if s in text] for where, text in reads.items()} == {
        where: [] for where in reads
    }
    assert json.loads(reads['detail'])['result']['error_type'] == MARK
    assert client.get(f'/api/episodes/{episode}/frames/0/screenshot').content == PNG
    # Every read comes from these rows: the same as record_episode stores from the JSON.
    record_episode(
        Trajectory.model_validate(body['trajectory']), RunResult.model_validate(body['result']),
        environment='signup_form', db_path=tmp_path / 'console.db',
    )  # fmt: skip
    with sqlite3.connect(tmp_path / 'console.db') as db:
        stored = db.execute(
            'SELECT environment, steps, total_reward, score, passed, has_verdict, error_type, '
            'frames, result FROM episodes ORDER BY rowid'
        ).fetchall()
        shots = db.execute('SELECT png FROM screenshots ORDER BY rowid').fetchall()
    assert stored[0] == stored[1] and shots == [(PNG,), (PNG,)]


def _stored(db: Path) -> tuple[int, int]:
    """How many episode rows and screenshot rows *db* holds."""
    with sqlite3.connect(db) as conn:
        return conn.execute(
            'SELECT (SELECT COUNT(*) FROM episodes), (SELECT COUNT(*) FROM screenshots)'
        ).fetchone()


@pytest.fixture()
def redaction_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def too_deep(*args: object, **kwargs: object) -> None:
        # What redaction raises for observation metadata nested 253 levels deep.
        raise ValueError('Maximum serialization depth exceeded')

    monkeypatch.setattr('deepgym.traces.redacted.to_jsonable_python', too_deep)


@pytest.mark.usefixtures('redaction_fails')
def test_an_episode_redaction_fails_on_is_refused_and_not_stored(tmp_path: Path) -> None:
    client = make_client(tmp_path)

    refused = client.post('/api/episodes', json=_episode())

    reason = 'The episode was not stored: redacting or storing it failed (ValueError)'
    assert (refused.status_code, refused.json()) == (422, {'detail': reason})
    assert _stored(tmp_path / 'console.db') == (0, 0)


def test_an_episode_storing_fails_on_is_refused_and_not_stored(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    # Half of an emoji's UTF-16 pair: JSON carries it escaped, and SQLite can't encode it.
    # It goes as JSON text: httpx can't encode it from json=.
    body = json.dumps({**_episode(), 'environment': 'signup_form \ud83d'})

    refused = client.post(
        '/api/episodes', content=body, headers={'content-type': 'application/json'}
    )

    reason = 'The episode was not stored: redacting or storing it failed (UnicodeEncodeError)'
    assert (refused.status_code, refused.json()) == (422, {'detail': reason})
    assert _stored(tmp_path / 'console.db') == (0, 0)


@pytest.mark.usefixtures('redaction_fails')
def test_a_trace_redaction_fails_on_is_not_recorded(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='Maximum serialization depth exceeded'):
        record_episode(graded_trace(), db_path=tmp_path / 'console.db')

    assert _stored(tmp_path / 'console.db') == (0, 0)  # the trace has a screenshot to store
