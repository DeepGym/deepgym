"""Tests for the job on a trace: ``/api/traces`` names the job whose episode wrote each trace,
on its rows and its detail, and lists the traces of one job."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym.console import job_store
from deepgym.console.db import connect
from deepgym.console.job_store import EpisodeKey, JobStore
from deepgym.console.run_store import RunStore
from deepgym.console.schemas import JobCreate, JobRef, RunSpec
from deepgym.traces import write_trace
from tests.console_client import make_client
from tests.test_console_traces import _ids, _three
from tests.test_dataset import _trace


@pytest.fixture()
def db(tmp_path: Path) -> Path:
    return tmp_path / 'console.db'


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    return make_client(tmp_path)


def _job(db: Path, name: str, *trace_ids: str, queued: int = 0) -> str:
    """Store a job named *name* with one episode written to each trace id, and *queued* more
    that have no trace yet; return the job's id."""
    environments = [f'env{n}' for n in range(len(trace_ids) + queued)]
    store = JobStore(db)
    job = store.create(
        JobCreate(name=name, environments=environments, agent='anthropic-completion', model='m'),
        'local',
    )
    for environment, trace_id in zip(environments, trace_ids):
        store.attach_trace(EpisodeKey(job.id, environment, 0), trace_id)
    return job.id


def _jobs(client: TestClient) -> dict[str, dict | None]:
    """The job of every row ``/api/traces`` lists, by trace id."""
    return {row['trace_id']: row['job'] for row in client.get('/api/traces').json()['traces']}


def test_the_store_gives_the_job_of_each_trace_an_episode_was_written_to(db: Path) -> None:
    nightly = _job(db, 'nightly', 't1', 't2', queued=1)

    by_trace = JobStore(db).jobs_by_trace()

    # The queued episode has no trace yet, so it is no key.
    assert by_trace == dict.fromkeys(('t1', 't2'), JobRef(id=nightly, name='nightly'))


def test_the_job_of_one_trace_is_found_through_the_index(db: Path) -> None:
    _job(db, 'nightly', 't1')

    with connect(db) as conn:
        plan = conn.execute(f'EXPLAIN QUERY PLAN {job_store._JOB_OF_ONE_TRACE}', ('t1',)).fetchall()

    assert any('USING INDEX job_episodes_trace_id' in row['detail'] for row in plan)


def test_a_row_names_the_job_whose_episode_wrote_its_trace(client: TestClient, db: Path) -> None:
    _three(db)
    nightly = _job(db, 'nightly', 't1', 't3', queued=1)
    unnamed = _job(db, '', 't2')

    assert _jobs(client) == {
        't1': {'id': nightly, 'name': 'nightly'},
        't2': {'id': unnamed, 'name': ''},
        't3': {'id': nightly, 'name': 'nightly'},
    }


def test_a_trace_no_job_wrote_has_no_job(client: TestClient, db: Path) -> None:
    _three(db)
    _job(db, 'nightly', 't1', queued=1)

    jobs = _jobs(client)

    assert (jobs['t2'], jobs['t3']) == (None, None)


def test_a_trace_file_names_its_job_as_a_stored_trace_does(
    client: TestClient, db: Path, tmp_path: Path
) -> None:
    write_trace(_trace('file'), tmp_path / 'traces' / 'file.jsonl')
    nightly = _job(db, 'nightly', 'file')

    assert _jobs(client) == {'file': {'id': nightly, 'name': 'nightly'}}


def test_the_list_keeps_the_traces_of_one_job(client: TestClient, db: Path) -> None:
    _three(db)
    nightly = _job(db, 'nightly', 't1', 't3')
    other = _job(db, 'other', 't2')

    listed = client.get('/api/traces', params={'job_id': nightly})

    assert (_ids(listed), listed.json()['total']) == (['t3', 't1'], 2)
    assert _ids(client.get('/api/traces', params={'job_id': other})) == ['t2']
    assert _ids(client.get('/api/traces', params={'job_id': 'no-such-job'})) == []
    # The filter values and counts are over every trace, as under any filter.
    assert listed.json()['facets'] == client.get('/api/traces').json()['facets']


def test_the_job_filter_joins_the_others(client: TestClient, db: Path) -> None:
    _three(db)
    nightly = _job(db, 'nightly', 't1', 't3')

    judged = client.get('/api/traces', params={'job_id': nightly, 'verdict': 'pass'})
    oldest = client.get('/api/traces', params={'job_id': nightly, 'sort': 'oldest', 'limit': 1})

    assert _ids(judged) == ['t1']
    assert (_ids(oldest), oldest.json()['total']) == (['t1'], 2)


def test_a_job_can_be_asked_for_only_once(client: TestClient) -> None:
    response = client.get('/api/traces', params=[('job_id', 'a'), ('job_id', 'b')])

    assert response.status_code == 422


def test_the_detail_names_the_job_its_row_names(client: TestClient, db: Path) -> None:
    _three(db)
    nightly = _job(db, 'nightly', 't1')

    assert client.get('/api/traces/t1').json()['job'] == {'id': nightly, 'name': 'nightly'}
    assert client.get('/api/traces/t2').json()['job'] is None


def test_an_attempt_names_the_job_its_trace_names_and_a_solution_run_none(
    client: TestClient, db: Path
) -> None:
    _three(db)
    nightly = _job(db, 'nightly', 't1')
    spec = RunSpec(
        environment='coin_change', solution='print(1)', reference=True, environment_sha256='h'
    )
    (run,) = RunStore(db).create_group([spec], 'local', 'local')

    jobs = {row['id']: row['job'] for row in client.get('/api/attempts').json()['attempts']}

    assert jobs == {
        'trace:t1': {'id': nightly, 'name': 'nightly'},
        'trace:t2': None,
        'trace:t3': None,
        f'run:{run.id}': None,
    }


def test_attempts_keep_the_traces_of_the_jobs_asked_for(client: TestClient, db: Path) -> None:
    _three(db)
    nightly, weekly = _job(db, 'nightly', 't1'), _job(db, 'weekly', 't3')

    def listed(*job_ids: str) -> list[str]:
        params = [('job_id', job_id) for job_id in job_ids]
        return [row['id'] for row in client.get('/api/attempts', params=params).json()['attempts']]

    # Repeated, it keeps either job's traces; a job with no trace keeps nothing.
    assert listed(nightly) == ['trace:t1']
    assert listed(nightly, weekly) == ['trace:t3', 'trace:t1']
    assert listed('no-such-job') == []
