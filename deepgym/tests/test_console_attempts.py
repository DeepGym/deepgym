"""Tests for the console's attempts API: traces and solution runs as one list."""

from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym.console import record_episode
from deepgym.console.db import connect, iso_utc
from deepgym.console.run_store import RunStore
from deepgym.console.schemas import RunSpec
from tests.console_client import make_client
from tests.test_console_tasksets import LOG, _result
from tests.test_dataset import _trace, _unjudged
from tests.trace_samples import STARTED


@pytest.fixture()
def db(tmp_path: Path) -> Path:
    return tmp_path / 'console.db'


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    return make_client(tmp_path)


def _spec(*, reference: bool) -> RunSpec:
    """A run of the log triage by its reference solution, or by a pasted one."""
    return RunSpec(
        environment=LOG, solution='print(1)', reference=reference, environment_sha256='h'
    )


def _rows(db: Path) -> dict[str, str]:
    """Three traces and three solution runs, a second apart; each one's row id by name.

    Oldest first: t1 (react-shell on m1, passed), t2 (coder on m2, environment ``other``,
    passed), a reference run that passed, t3 (m1, no verdict), a pasted solution that
    failed without a verdict, a reference run still queued. The runs are one group, of
    the log triage.
    """
    for trace in (
        _trace('t1', 'a', started=1),
        _trace('t2', 'b', started=2, env_name='other', agent='coder', model='m2'),
        _unjudged('t3', 'c', started=4),
    ):
        record_episode(trace, db_path=db)
    store = RunStore(db)
    reference, pasted, queued = store.create_group(
        [_spec(reference=True), _spec(reference=False), _spec(reference=True)], 'local', 'local'
    )
    store.complete(reference.id, _result(1.0, True), 5.0)
    store.fail(pasted.id, 'sandbox_error', 'sandbox vanished', 7.0)
    with connect(db) as conn:
        for run, seconds in ((reference, 3), (pasted, 5), (queued, 6)):
            started = iso_utc(STARTED + timedelta(seconds=seconds))
            conn.execute('UPDATE runs SET created_at = ? WHERE id = ?', (started, run.id))
    return {
        't1': 'trace:t1',
        't2': 'trace:t2',
        't3': 'trace:t3',
        'reference': f'run:{reference.id}',
        'pasted': f'run:{pasted.id}',
        'queued': f'run:{queued.id}',
        'group': reference.group_id,
    }


@pytest.fixture()
def rows(client: TestClient, db: Path) -> dict[str, str]:
    return _rows(db)


def _by_id(client: TestClient) -> dict[str, dict]:
    """Every row ``/api/attempts`` lists, by its id."""
    return {row['id']: row for row in client.get('/api/attempts').json()['attempts']}


def test_traces_and_solution_runs_are_one_list_newest_first(
    client: TestClient, rows: dict[str, str]
) -> None:
    body = client.get('/api/attempts').json()

    assert [row['id'] for row in body['attempts']] == [
        rows[name] for name in ('queued', 'pasted', 't3', 'reference', 't2', 't1')
    ]
    assert body['total'] == 6


def test_runs_started_together_keep_the_order_of_the_runs_list(
    client: TestClient, db: Path
) -> None:
    # One group has one start time, so only the order they were queued in tells them apart.
    RunStore(db).create_group([_spec(reference=True)] * 5, 'local', 'local')

    listed = [row['run_id'] for row in client.get('/api/attempts').json()['attempts']]

    assert listed == [run['id'] for run in client.get('/api/runs').json()['runs']]


def test_a_trace_is_listed_before_a_run_of_the_same_instant(client: TestClient, db: Path) -> None:
    record_episode(_trace('t1', 'a', started=1), db_path=db)
    (run,) = RunStore(db).create_group([_spec(reference=True)], 'local', 'local')
    with connect(db) as conn:
        instant = iso_utc(STARTED + timedelta(seconds=1))
        conn.execute('UPDATE runs SET created_at = ? WHERE id = ?', (instant, run.id))

    newest = [row['id'] for row in client.get('/api/attempts').json()['attempts']]
    oldest = client.get('/api/attempts', params={'sort': 'oldest'}).json()['attempts']

    assert newest == ['trace:t1', f'run:{run.id}']
    assert [row['id'] for row in oldest] == newest[::-1]


def test_a_trace_is_an_attempt_by_its_agent_and_model(
    client: TestClient, rows: dict[str, str]
) -> None:
    traces = {row['trace_id']: row for row in client.get('/api/traces').json()['traces']}

    attempt, trace = _by_id(client)[rows['t1']], traces['t1']

    assert attempt['solver'] == {
        'kind': 'model',
        'agent': 'react-shell',
        'model': 'm1',
        'id': '["model", "react-shell", "m1"]',
    }
    assert (attempt['trace_id'], attempt['run_id'], attempt['group_id']) == ('t1', None, None)
    assert (attempt['status'], attempt['verdict']) == ('completed', 'pass')
    assert (attempt['has_verdict'], attempt['passed'], attempt['score']) == (True, True, 1.0)
    for shared in ('environment', 'title', 'error_type', 'steps', 'duration_ms', 'started_at'):
        assert attempt[shared] == trace[shared]
    assert attempt['steps'] > 0


def test_a_trace_judged_by_nothing_has_no_verdict(client: TestClient, rows: dict[str, str]) -> None:
    unjudged = _by_id(client)[rows['t3']]

    assert (unjudged['status'], unjudged['verdict']) == ('completed', 'no_verdict')
    assert (unjudged['has_verdict'], unjudged['passed'], unjudged['score']) == (False, None, None)
    assert unjudged['error_type'] == 'sandbox_error'


def test_a_judged_failure_reads_fail_for_a_trace_and_for_a_run(
    client: TestClient, db: Path
) -> None:
    record_episode(_trace('lost', 'a', passed=False, score=0.4, started=1), db_path=db)
    store = RunStore(db)
    (run,) = store.create_group([_spec(reference=False)], 'local', 'local')
    store.complete(run.id, _result(0.4, False), 5.0)

    failed = client.get('/api/attempts', params={'verdict': 'fail'}).json()

    assert {row['id'] for row in failed['attempts']} == {'trace:lost', f'run:{run.id}'}
    for row in failed['attempts']:
        assert (row['status'], row['verdict']) == ('completed', 'fail')
        assert (row['has_verdict'], row['passed'], row['score']) == (True, False, 0.4)
    assert failed['facets']['verdicts'] == {'pass': 0, 'fail': 2, 'no_verdict': 0}


def test_a_trace_with_no_environment_is_listed_and_names_none(client: TestClient, db: Path) -> None:
    named = _trace('bare', 'a', started=1)
    nameless = named.provenance.env.model_copy(update={'name': None})
    provenance = named.provenance.model_copy(update={'env': nameless})
    record_episode(named.model_copy(update={'provenance': provenance}), db_path=db)
    record_episode(_trace('t2', 'b', started=2), db_path=db)

    body = client.get('/api/attempts').json()

    assert [(row['id'], row['environment']) for row in body['attempts']] == [
        ('trace:t2', 'write_notes'),
        ('trace:bare', None),
    ]
    assert body['facets']['environments'] == ['write_notes']


def test_a_trace_not_scored_yet_is_incomplete(client: TestClient, db: Path) -> None:
    unscored = _trace('open', 'a', started=1).model_copy(
        update={'result': None, 'finished_at': None}
    )
    record_episode(unscored, db_path=db)

    (attempt,) = client.get('/api/attempts').json()['attempts']

    assert (attempt['id'], attempt['status']) == ('trace:open', 'incomplete')
    assert (attempt['has_verdict'], attempt['verdict']) == (False, 'no_verdict')
    assert attempt['duration_ms'] is None


def test_a_solution_run_is_an_attempt_by_the_reference_or_a_pasted_solution(
    client: TestClient, rows: dict[str, str]
) -> None:
    attempts = _by_id(client)

    reference, pasted = attempts[rows['reference']], attempts[rows['pasted']]

    run_id = rows['reference'].removeprefix('run:')
    assert reference == {
        'id': rows['reference'],
        'solver': {
            'kind': 'reference',
            'agent': None,
            'model': None,
            'id': '["reference", null, null]',
        },
        'environment': LOG,
        'title': 'CVE-2021-44228 Log Triage',  # its registered name
        'status': 'completed',
        'provider': 'local',
        'has_verdict': True,
        'score': 1.0,
        'passed': True,
        'error_type': None,
        'verdict': 'pass',
        'steps': None,
        'duration_ms': 5.0,
        'started_at': '2026-10-01T12:00:03Z',
        'trace_id': None,
        'run_id': run_id,
        'group_id': rows['group'],
        'job': None,
    }
    assert pasted['solver']['kind'] == 'pasted'
    assert (pasted['status'], pasted['verdict']) == ('failed', 'no_verdict')
    assert (pasted['has_verdict'], pasted['passed'], pasted['score']) == (False, None, None)
    assert pasted['error_type'] == 'sandbox_error'


def test_an_attempt_at_a_registered_gym_has_its_name_any_other_its_recorded_one(
    client: TestClient, db: Path
) -> None:
    for trace_id, environment in (('t1', LOG), ('t2', '3c9a1e70-5f1d')):
        record_episode(_trace(trace_id, env_name=environment), db_path=db)
    unknown = _spec(reference=False).model_copy(update={'environment': 'not_a_gym'})
    RunStore(db).create_group([_spec(reference=True), unknown], 'local', 'local')

    titles = {
        (row['environment'], row['solver']['kind']): row['title'] for row in _by_id(client).values()
    }

    assert titles == {
        (LOG, 'model'): 'CVE-2021-44228 Log Triage',
        ('3c9a1e70-5f1d', 'model'): '3c9a1e70-5f1d',
        (LOG, 'reference'): 'CVE-2021-44228 Log Triage',
        ('not_a_gym', 'pasted'): 'not_a_gym',
    }


def test_a_finished_run_nothing_judged_has_no_verdict(client: TestClient, db: Path) -> None:
    store = RunStore(db)
    (run,) = store.create_group([_spec(reference=True)], 'local', 'local')
    unjudged = _result(1.0, True).model_copy(update={'error_type': 'sandbox_error', 'exit_code': 2})
    store.complete(run.id, unjudged, 5.0)

    (attempt,) = client.get('/api/attempts').json()['attempts']

    # Full marks beside its own error: nothing judged the run, so 1.0 is no score of it.
    assert (attempt['status'], attempt['verdict']) == ('completed', 'no_verdict')
    assert (attempt['has_verdict'], attempt['passed'], attempt['score']) == (False, None, None)
    assert attempt['error_type'] == 'sandbox_error'


def test_a_queued_run_is_listed_without_a_verdict(client: TestClient, rows: dict[str, str]) -> None:
    queued = _by_id(client)[rows['queued']]

    assert (queued['status'], queued['verdict']) == ('queued', 'no_verdict')
    assert (queued['has_verdict'], queued['score'], queued['duration_ms']) == (False, None, None)


def test_a_run_that_started_is_listed_as_running(client: TestClient, db: Path) -> None:
    store = RunStore(db)
    (run,) = store.create_group([_spec(reference=True)], 'local', 'local')
    store.start(run.id, 'h')

    (attempt,) = client.get('/api/attempts').json()['attempts']

    assert (attempt['status'], attempt['verdict']) == ('running', 'no_verdict')
    assert (attempt['has_verdict'], attempt['score'], attempt['duration_ms']) == (False, None, None)
