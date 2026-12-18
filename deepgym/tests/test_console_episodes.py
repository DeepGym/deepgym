"""Tests for recording and replaying episodes in the console."""

import base64
import json
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym import DeepGym
from deepgym.console import record_episode
from deepgym.console.db import connect
from deepgym.console.episode_store import EpisodeStore
from deepgym.models import Action, MultiTurnEnvironment, Observation, RunResult, Trajectory
from deepgym.traces import Trace
from tests.console_client import make_client
from tests.trace_samples import graded_trace, imported_trace

PNG = b'\x89PNG\r\n\x1a\n fake image bytes'


def _trajectory() -> Trajectory:
    shot = base64.b64encode(PNG).decode()
    first = Observation(content='form loaded', step=0, screenshot=shot)
    second = Observation(content='name typed', step=1, screenshot=shot)
    final = Observation(content='saved', step=2, done=True, metadata={'exit_code': 0})
    return Trajectory(
        steps=[
            (first, Action(action_type='click', x=10, y=20)),
            (second, Action(action_type='done')),
        ],
        final_observation=final,
        total_reward=0.5,
        step_rewards=[0.25, 0.25],
    )


def _result(**changes: object) -> RunResult:
    fields = {
        'score': 1.0, 'passed': True, 'output': '3/3', 'stderr': '', 'exit_code': 0,
        'execution_time_ms': 5.0, 'sandbox_id': 'sb-1',
    }  # fmt: skip
    return RunResult.model_validate({**fields, **changes})


# A provider or verifier that failed gave no verdict; a 0 the policy earned, a model fault
# included, is one.
PROVIDER_ERROR = _result(
    score=0.0, passed=False, output='provider unreachable', exit_code=1, error_type='provider_error'
)
VERIFIER_CRASH = _result(score=0.0, passed=False, output='Traceback', exit_code=2)
SCORED_ZERO = _result(score=0.0, passed=False, output='0/3', exit_code=1)
MODEL_FAULT = _result(
    score=0.0, passed=False, output='timed out', exit_code=1, error_type='solution_timeout'
)


@pytest.fixture()
def db(tmp_path: Path) -> Path:
    return tmp_path / 'console.db'


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    return make_client(tmp_path)


def test_post_and_replay(client: TestClient) -> None:
    body = {
        'environment': 'signup_form',
        'trajectory': _trajectory().model_dump(mode='json'),
        'result': _result().model_dump(mode='json'),
    }

    response = client.post('/api/episodes', json=body)

    assert response.status_code == 201
    summary = response.json()
    assert (summary['steps'], summary['total_reward'], summary['passed']) == (2, 0.5, True)
    detail = client.get(f'/api/episodes/{summary["id"]}').json()
    frames = detail['frames']
    assert [f['content'] for f in frames] == ['form loaded', 'name typed', 'saved']
    assert frames[0]['action'] == {**frames[0]['action'], 'action_type': 'click', 'x': 10}
    assert [f['reward'] for f in frames] == [0.25, 0.25, None]
    assert [f['has_screenshot'] for f in frames] == [True, True, False]
    assert frames[2]['action'] is None
    assert detail['result']['output'] == '3/3'


def _judged(trajectory: Trajectory) -> dict[str, object]:
    """A posted episode of *trajectory* with a verdict, so the UI shows it."""
    return {
        'environment': 'signup_form',
        'trajectory': trajectory.model_dump(mode='json'),
        'result': _result().model_dump(mode='json'),
    }


def test_screenshots_are_served_as_png(client: TestClient) -> None:
    episode_id = client.post('/api/episodes', json=_judged(_trajectory())).json()['id']

    shot = client.get(f'/api/episodes/{episode_id}/frames/1/screenshot')

    assert shot.status_code == 200
    assert shot.headers['content-type'] == 'image/png'
    assert shot.content == PNG
    assert shot.headers['cache-control'] == 'private, max-age=31536000, immutable'
    assert shot.headers['vary'] == 'X-DeepGym-Token'
    assert client.get(f'/api/episodes/{episode_id}/frames/2/screenshot').status_code == 404


def _unverified() -> Trace:
    """A trace no step verifier graded: its trajectory's step rewards are placeholder 0s."""
    imported = imported_trace()
    steps = tuple(
        step.model_copy(update={'reward': None, 'step_verifier': None}) for step in imported.steps
    )
    return imported.model_copy(update={'trace_id': 'unverified', 'steps': steps})


def _rewards(client: TestClient, episode_id: str) -> list[float | None]:
    frames = client.get(f'/api/episodes/{episode_id}').json()['frames']
    return [frame['reward'] for frame in frames]


def test_trace_without_a_step_verifier_replays_without_step_rewards(
    client: TestClient, db: Path
) -> None:
    unverified = _unverified()
    assert unverified.to_trajectory().step_rewards == [0.0, 0.0]  # the session's placeholders

    episode_id = record_episode(unverified, db_path=db)

    assert _rewards(client, episode_id) == [None, None, None]


@pytest.mark.parametrize('trace', [graded_trace(), imported_trace()], ids=['graded', 'imported'])
def test_trace_a_step_verifier_graded_replays_its_step_rewards(
    client: TestClient, db: Path, trace: Trace
) -> None:
    episode_id = record_episode(trace, db_path=db)

    assert _rewards(client, episode_id) == [0.5, 0.5, None]


@pytest.mark.parametrize(
    ('step_verified', 'rewards'),
    [
        (False, [None, None, None]),  # its step rewards are the session's placeholders
        (True, [0.25, 0.25, None]),
        (None, [0.25, 0.25, None]),  # built by hand or by an older deepgym: as recorded
    ],
)
def test_a_trajectory_no_step_verifier_graded_is_stored_without_step_rewards(
    client: TestClient, step_verified: bool | None, rewards: list[float | None]
) -> None:
    trajectory = _trajectory().model_copy(update={'step_verified': step_verified})

    episode_id = client.post('/api/episodes', json=_judged(trajectory)).json()['id']

    assert _rewards(client, episode_id) == rewards


def test_a_session_without_a_step_verifier_is_recorded_without_step_rewards(
    client: TestClient, db: Path
) -> None:
    env = MultiTurnEnvironment(task='Write hello to out.txt', final_verifier_code='print(1.0)\n')
    with DeepGym(mode='local').session(env) as session:
        session.start()
        session.step(Action(action_type='bash', content='echo hello > out.txt'))
    assert session.trajectory.step_rewards == [0.0]  # a placeholder: nothing graded the step

    episode_id = record_episode(session.trajectory, _result(), environment='write_out', db_path=db)

    assert _rewards(client, episode_id) == [None]


def test_an_episode_an_older_deepgym_stored_replays_its_trace_step_rewards(
    client: TestClient, db: Path
) -> None:
    """An older deepgym stored placeholder 0s as the step rewards of a trace no step verifier
    graded, and of one imported without its step verifier's fingerprint. The replay takes
    the rewards from the trace stored with the episode instead."""
    # Its trajectories did not say whether a step verifier graded them.
    placeholders = _unverified().to_trajectory().model_copy(update={'step_verified': None})
    assert placeholders.step_rewards == [0.0, 0.0]
    store = EpisodeStore(db)
    unverified, imported, unreadable, bare = (
        store.add(placeholders, graded_trace().result).id for _ in range(4)
    )
    with connect(db) as conn:
        conn.executemany(
            'UPDATE episodes SET trace = ? WHERE id = ?',
            [
                (_unverified().model_dump_json(), unverified),
                (imported_trace().model_dump_json(), imported),
                ('{"trace_id": "unverified"', unreadable),
            ],
        )

    assert _rewards(client, unverified) == [None, None, None]
    assert _rewards(client, imported) == [0.5, 0.5, None]
    # Without a trace that reads, nothing says what the rewards were: kept as stored.
    assert _rewards(client, unreadable) == [0.0, 0.0, None]
    assert _rewards(client, bare) == [0.0, 0.0, None]


def test_frames_that_are_not_the_stored_trace_trajectory_keep_their_rewards(
    client: TestClient, db: Path
) -> None:
    """A deepgym that paired frames with steps another way stored other frames than the
    trace's trajectory has now, so no step says which reward is whose: kept as stored."""
    whole = imported_trace().to_trajectory()
    shorter = Trajectory(
        steps=whole.steps[:1],
        final_observation=whole.final_observation,
        total_reward=0.25,
        step_rewards=[0.25],
    )
    episode_id = EpisodeStore(db).add(shorter, _result()).id
    with connect(db) as conn:
        conn.execute(
            'UPDATE episodes SET trace = ? WHERE id = ?',
            (imported_trace().model_dump_json(), episode_id),
        )

    assert _rewards(client, episode_id) == [0.25, None]


def _with_a_screenshot_on_step_3(png: bytes) -> Trace:
    """The graded trace with a second screenshot, *png*, on what its last step produced."""
    graded = graded_trace()
    last = graded.steps[-1]
    seen = last.observation.model_copy(update={'screenshot': base64.b64encode(png).decode()})
    steps = (*graded.steps[:-1], last.model_copy(update={'observation': seen}))
    return graded.model_copy(update={'steps': steps})


def test_episode_recorded_from_a_trace_returns_it_with_a_url_for_each_screenshot(
    client: TestClient, db: Path
) -> None:
    later = PNG + b' of step 3'
    trace = _with_a_screenshot_on_step_3(later)
    linked = trace.model_dump(mode='json')
    linked['initial_observation']['screenshot'] = '/api/traces/trace0001/steps/0/screenshot'
    linked['steps'][2]['observation']['screenshot'] = '/api/traces/trace0001/steps/3/screenshot'
    episode_id = record_episode(trace, db_path=db)

    detail = client.get(f'/api/episodes/{episode_id}').json()

    # Steps 1 and 2 have no screenshot, so theirs stay null.
    assert detail['trace'] == linked
    served = [client.get(f'/api/traces/trace0001/steps/{step}/screenshot') for step in (0, 3)]
    assert [(shot.headers['content-type'], shot.content) for shot in served] == [
        ('image/png', base64.b64decode(graded_trace().initial_observation.screenshot)),
        ('image/png', later),
    ]
    # The frames number another way: the rejected step 2 has no frame, so step 3's is frame 2.
    assert [frame['has_screenshot'] for frame in detail['frames']] == [True, False, True]
    assert client.get(f'/api/episodes/{episode_id}/frames/2/screenshot').content == later
    assert EpisodeStore(db).get(episode_id).trace == trace  # the stored copy keeps them


def test_an_episode_cut_short_is_not_shown_and_the_finished_one_serves_its_screen(
    client: TestClient, db: Path
) -> None:
    """Cut short, an episode has no verdict yet, so the UI leaves it out. The finished one's
    URLs are the trace's, which serves the copy that got furthest: a step both copies hold
    is the same in each."""
    finished = _with_a_screenshot_on_step_3(PNG + b' of step 3')
    midway = finished.model_copy(
        update={'steps': finished.steps[:1], 'result': None, 'finished_at': None}
    )
    early = record_episode(midway, db_path=db)
    late = record_episode(finished, db_path=db)

    shown = client.get(f'/api/episodes/{late}').json()['trace']

    assert client.get(f'/api/episodes/{early}').status_code == 404
    served = client.get(shown['initial_observation']['screenshot'])
    assert served.content == base64.b64decode(midway.initial_observation.screenshot)


def test_a_screenshot_url_is_409_while_the_copies_of_the_trace_disagree(
    client: TestClient, db: Path
) -> None:
    """Each episode still returns its own copy and its frames; the trace routes pick none."""
    trace = graded_trace()
    episodes = [
        record_episode(copy, db_path=db)
        for copy in (trace, trace.model_copy(update={'task': 'Another task'}))
    ]

    details = [client.get(f'/api/episodes/{episode}').json() for episode in episodes]

    assert [detail['trace']['task'] for detail in details] == [trace.task, 'Another task']
    url = details[0]['trace']['initial_observation']['screenshot']
    assert url == details[1]['trace']['initial_observation']['screenshot']
    assert client.get(url).status_code == 409
    for episode in episodes:
        frame = client.get(f'/api/episodes/{episode}/frames/0/screenshot')
        assert frame.content == base64.b64decode(trace.initial_observation.screenshot)


def test_episode_trace_has_each_step_timing_usage_messages_and_verifier_output(
    client: TestClient, db: Path
) -> None:
    episode_id = record_episode(graded_trace(), db_path=db)

    trace = client.get(f'/api/episodes/{episode_id}').json()['trace']

    steps = trace['steps']
    assert (trace['provenance']['started_at'], trace['finished_at']) == (
        '2026-10-01T12:00:00Z',
        '2026-10-01T12:00:04Z',
    )
    assert [(step['index'], step['timestamp'], step['duration_ms']) for step in steps] == [
        (1, '2026-10-01T12:00:01Z', 40.0),
        (2, '2026-10-01T12:00:02Z', 1.0),
        (3, '2026-10-01T12:00:03Z', 30.0),
    ]
    assert [(step['usage']['input_tokens'], step['cost_usd']) for step in steps] == [
        (1200, 0.0042),
        (60, 0.0011),
        (30, 0.0009),
    ]
    assert [step['step_verifier'] for step in steps] == [{'score': 0.5}, None, {'score': 0.5}]
    assert [[message['role'] for message in step['messages']] for step in steps] == [
        ['system', 'user', 'assistant'],
        ['tool', 'assistant'],
        ['user', 'assistant'],
    ]


def test_episode_recorded_from_a_trajectory_has_no_trace(client: TestClient, db: Path) -> None:
    episode_id = record_episode(_trajectory(), _result(), environment='todo_list', db_path=db)

    detail = client.get(f'/api/episodes/{episode_id}').json()

    assert detail['trace'] is None
    assert [f['content'] for f in detail['frames']] == ['form loaded', 'name typed', 'saved']


def _holding_nan(trace: Trace) -> str:
    """The stored *trace* with a NaN in it: pydantic reads it and SQLite's ``json_valid``
    refuses it, so no trace route serves it."""
    text = trace.model_dump_json().replace('"exit_code":0', '"exit_code":NaN', 1)
    assert Trace.model_validate_json(text).trace_id == trace.trace_id
    return text


@pytest.mark.parametrize(
    'stored',
    ['{"trace_id": "trace0001"', '{"trace_id": 1}', _holding_nan(graded_trace())],
    ids=['broken_json', 'not_a_trace', 'nan'],
)
def test_episode_whose_stored_trace_does_not_read_replays_without_it(
    client: TestClient, db: Path, stored: str
) -> None:
    """No trace means no screenshot URL either, so none is handed out that would be a 404."""
    episode_id = record_episode(graded_trace(), db_path=db)
    with connect(db) as conn:
        conn.execute('UPDATE episodes SET trace = ? WHERE id = ?', (stored, episode_id))

    detail = client.get(f'/api/episodes/{episode_id}').json()

    assert detail['trace'] is None
    assert [f['content'] for f in detail['frames']] == ['$ ', '', '']
    assert client.get('/api/traces').json()['unreadable'] == [episode_id]


def test_episode_keeps_its_own_copy_of_a_trace_stored_twice(client: TestClient, db: Path) -> None:
    """An episode recorded mid-episode keeps the copy its frames replay, though the UI shows
    it only once graded; the trace routes show the copy that got furthest."""
    finished = graded_trace()
    midway = finished.model_copy(
        update={'steps': finished.steps[:1], 'result': None, 'finished_at': None}
    )
    early = record_episode(midway, db_path=db)
    late = record_episode(finished, db_path=db)

    own = client.get(f'/api/episodes/{late}').json()['trace']
    merged = client.get(f'/api/traces/{finished.trace_id}').json()['trace']

    store = EpisodeStore(db)
    assert [store.get(episode).trace for episode in (early, late)] == [midway, finished]
    assert (own['status'], len(own['steps'])) == ('complete', 3)
    assert (merged['status'], len(merged['steps'])) == ('complete', 3)


def test_listed_episodes_carry_no_trace(client: TestClient, db: Path) -> None:
    record_episode(graded_trace(), db_path=db)

    (listed,) = client.get('/api/episodes').json()['episodes']

    assert 'trace' not in listed


@pytest.mark.parametrize(
    'shot',
    ['not base64!', 'aGVsbG8=é', 'aGVsbG8=\ud83d'],
    ids=['not-base64', 'not-ascii', 'half-a-surrogate-pair'],
)
def test_bad_screenshot_is_rejected(client: TestClient, db: Path, shot: str) -> None:
    trajectory = _trajectory().model_dump(mode='json')
    trajectory['steps'][0][0]['screenshot'] = shot
    # As JSON text: httpx can't encode half a surrogate pair from json=.
    body = json.dumps({'trajectory': trajectory})

    response = client.post(
        '/api/episodes', content=body, headers={'content-type': 'application/json'}
    )

    assert response.status_code == 422
    # binascii.Error is a ValueError: the route must catch it before its ValueError branch.
    assert response.json()['detail'].startswith('A screenshot is not valid base64')
    with connect(db) as conn:
        stored = conn.execute(
            'SELECT (SELECT COUNT(*) FROM episodes), (SELECT COUNT(*) FROM screenshots)'
        ).fetchone()
    assert tuple(stored) == (0, 0)


def test_record_episode_helper(client: TestClient, db: Path) -> None:
    episode_id = record_episode(_trajectory(), _result(), environment='todo_list', db_path=db)

    listed = client.get('/api/episodes?environment=todo_list').json()

    assert [e['id'] for e in listed['episodes']] == [episode_id]
    assert (listed['total'], listed['episodes'][0]['score']) == (1, 1.0)
    assert client.get('/api/episodes?environment=other').json() == {
        'episodes': [],
        'total': 0,
        'environments': ['todo_list'],
    }


def test_filter_by_environment_and_verdict(client: TestClient, db: Path) -> None:
    recorded = {
        'passed': ('todo_list', _result()),
        'failed': ('todo_list', SCORED_ZERO),
        'model_fault': ('signup_form', MODEL_FAULT),
        'no_verdict': ('checkout', PROVIDER_ERROR),
        'unscored': ('', None),
    }
    ids = {
        name: record_episode(_trajectory(), result, environment=env, db_path=db)
        for name, (env, result) in recorded.items()
    }

    def listed(query: str) -> tuple[list[str], int]:
        page = client.get(f'/api/episodes?{query}').json()
        # Only environments with an episode shown: checkout's has no verdict.
        assert page['environments'] == ['signup_form', 'todo_list']
        return sorted(e['id'] for e in page['episodes']), page['total']

    assert listed('verdict=passed') == ([ids['passed']], 1)
    assert listed('verdict=failed') == (sorted([ids['failed'], ids['model_fault']]), 2)
    # The UI shows no episode without a verdict, so these filters find none.
    assert listed('verdict=no_verdict') == ([], 0)
    assert listed('verdict=unscored') == ([], 0)
    assert listed('environment=checkout') == ([], 0)
    assert listed('environment=signup_form&verdict=failed') == ([ids['model_fault']], 1)
    assert client.get('/api/episodes?verdict=nope').status_code == 422


@pytest.mark.parametrize(
    ('result', 'verdict'),
    [
        (SCORED_ZERO, (0.0, False, True, None)),
        (MODEL_FAULT, (0.0, False, True, 'solution_timeout')),
    ],
    ids=['scored_zero', 'model_fault'],
)
def test_a_zero_the_policy_earned_is_a_verdict(
    client: TestClient,
    db: Path,
    result: RunResult,
    verdict: tuple[float, bool, bool, str | None],
) -> None:
    record_episode(_trajectory(), result, environment='todo_list', db_path=db)

    (listed,) = client.get('/api/episodes').json()['episodes']
    detail = client.get(f'/api/episodes/{listed["id"]}').json()

    for episode in (listed, detail):
        fields = (
            episode['score'],
            episode['passed'],
            episode['has_verdict'],
            episode['error_type'],
        )
        assert fields == verdict
    assert detail['result'] == result.model_dump(mode='json')


@pytest.mark.parametrize(
    ('result', 'verdict'),
    [
        (PROVIDER_ERROR, (None, None, False, 'provider_error')),
        (VERIFIER_CRASH, (None, None, False, 'verifier_error')),
        (None, (None, None, None, None)),
    ],
    ids=['provider_error', 'verifier_crash', 'unscored'],
)
def test_episode_without_a_verdict_is_stored_as_no_score_and_not_shown(
    client: TestClient,
    db: Path,
    result: RunResult | None,
    verdict: tuple[None, None, bool | None, str | None],
) -> None:
    episode_id = record_episode(_trajectory(), result, environment='todo_list', db_path=db)

    detail = client.get(f'/api/episodes/{episode_id}')
    shot = client.get(f'/api/episodes/{episode_id}/frames/0/screenshot')

    stored = EpisodeStore(db).get(episode_id)
    assert (stored.score, stored.passed, stored.has_verdict, stored.error_type) == verdict
    assert client.get('/api/episodes').json() == {'episodes': [], 'total': 0, 'environments': []}
    assert (detail.status_code, detail.json()['detail']) == (404, f'Episode {episode_id} not found')
    assert (shot.status_code, shot.json()['detail']) == (404, 'No screenshot')


def test_old_database_gains_verdicts_from_stored_results(tmp_path: Path, db: Path) -> None:
    with sqlite3.connect(db) as conn:
        conn.execute(
            'CREATE TABLE episodes (id TEXT PRIMARY KEY, environment TEXT NOT NULL, '
            'steps INTEGER NOT NULL, total_reward REAL NOT NULL, score REAL, passed INTEGER, '
            'frames TEXT NOT NULL, result TEXT, created_at TEXT NOT NULL, trace TEXT)'
        )
        conn.executemany(
            "INSERT INTO episodes VALUES (?, 'e', 0, 0, ?, ?, '[]', ?, ?, NULL)",
            [
                ('crashed', 0.0, False, PROVIDER_ERROR.model_dump_json(), 't3'),
                ('zero', 0.0, False, SCORED_ZERO.model_dump_json(), 't2'),
                ('unscored', None, None, None, 't1'),
            ],
        )
    conn.close()

    listed = make_client(tmp_path).get('/api/episodes').json()['episodes']

    assert [e['id'] for e in listed] == ['zero']  # the only one with a verdict
    stored = [EpisodeStore(db).get(episode) for episode in ('crashed', 'zero', 'unscored')]
    assert [(e.id, e.score, e.has_verdict, e.error_type) for e in stored] == [
        ('crashed', None, False, 'provider_error'),
        ('zero', 0.0, True, None),
        ('unscored', None, None, None),
    ]


def test_every_episode_is_reachable_a_page_at_a_time(client: TestClient, db: Path) -> None:
    store = EpisodeStore(db)
    newest_first = [
        store.add(Trajectory(), _result(), environment='todo_list').id for _ in range(201)
    ][::-1]

    everything = client.get('/api/episodes').json()
    first = client.get('/api/episodes?limit=25').json()
    last = client.get('/api/episodes?offset=200&limit=25').json()

    assert everything['total'] == 201
    assert [e['id'] for e in everything['episodes']] == newest_first
    assert (first['total'], [e['id'] for e in first['episodes']]) == (201, newest_first[:25])
    assert (last['total'], [e['id'] for e in last['episodes']]) == (201, newest_first[200:])


def test_unknown_episode_is_404(client: TestClient) -> None:
    assert client.get('/api/episodes/nope').status_code == 404
