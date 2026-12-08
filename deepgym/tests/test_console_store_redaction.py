"""Runs and job episodes are stored redacted, as a trace holds the same output: a run's
result and error, a job episode's grade and error. No read of them shows a secret, a run
redaction fails on is still recorded with its verdict, and a run's solution is kept whole,
as a trace keeps the graded code. Every key here is fake."""

import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym import DeepGym
from deepgym.agents.base import AgentResult, Budget
from deepgym.agents.completion import Reply
from deepgym.console import job_runner
from deepgym.console.job_store import EpisodeKey, JobStore
from deepgym.console.run_store import RunStore
from deepgym.console.schemas import JobCreate, RunSpec
from deepgym.exceptions import SandboxError
from deepgym.models import Action, CaseResult, Environment, Observation, RunResult
from deepgym.redaction import MARK
from deepgym.registry import load_environment
from deepgym.session import Session
from deepgym.traces import TracedSession, load_trace, traces_dir
from tests.agents.test_cli_found_when_hidden import GITHUB
from tests.agents.test_trace_redaction import KEY
from tests.console_client import make_client
from tests.console_jobs_support import serve_env, start_job, wait_job
from tests.test_console import _wait_finished
from tests.test_console_compare import _result
from tests.test_console_job_usage import PricedAgent
from tests.test_console_jobs import CLI_JOB, _cli_env
from tests.test_redacted_traces import PASSWORD, REVEALED
from tests.test_redaction_glued import AWS

SECRETS = (KEY, PASSWORD, AWS, GITHUB)
"""A token found by its prefix, the value of a ``NAME=value`` line, and a key with a token glued
to it, found only once the key is hidden."""

LEAKY = _result(
    0.0, output=f'used {KEY}', stderr=REVEALED, exit_code=1, error_type=f'{AWS}{GITHUB}',
    metrics={KEY: [REVEALED]}, cases=[CaseResult(passed=False, actual_summary=f'{AWS}{GITHUB}')],
)  # fmt: skip
"""A grade showing each secret; its error type is made up, so it has no verdict."""

RAISED = f'The sandbox said:\n{REVEALED}and {AWS}{GITHUB}'
SOLUTION = f'TOKEN = "{KEY}"\n'


def _shown(text: str) -> list[str]:
    return [secret for secret in SECRETS if secret in text]


def _rows(db: Path, table: str) -> list[dict[str, object]]:
    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute(f'SELECT * FROM {table}')]


def _grade_or_raise(self: DeepGym, env: Environment, model_output: str) -> RunResult:
    """Stand-in for ``dg.run``: fizzbuzz is graded with every secret, anything else raises."""
    if env.name == 'fizzbuzz':
        return LEAKY
    raise SandboxError(RAISED)


@pytest.fixture()
def runs_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """A console whose runs are graded by :func:`_grade_or_raise`."""
    monkeypatch.setattr(DeepGym, 'run', _grade_or_raise)
    with make_client(tmp_path, allow_local_exec=True) as client:
        yield client


def test_runs_are_stored_and_read_redacted_with_their_solution_whole(
    runs_client: TestClient, tmp_path: Path
) -> None:
    body = {'environments': ['fizzbuzz', 'coin_change'], 'solution': SOLUTION, 'mode': 'local'}
    groups = [runs_client.post('/api/runs', json=body).json() for _ in range(2)]
    runs = [_wait_finished(runs_client, run['id']) for group in groups for run in group]

    a, b = (group[0]['group_id'] for group in groups)
    reads = {
        'list': runs_client.get('/api/runs').text,
        'stats': runs_client.get('/api/runs/stats').text,
        'attempts': runs_client.get('/api/attempts').text,
        'compare': runs_client.get(f'/api/runs/compare?a={a}&b={b}').text,
        **{f'run {n}': json.dumps(run | {'solution': None}) for n, run in enumerate(runs)},
        **{
            f'row {n}': json.dumps(row | {'solution': None})
            for n, row in enumerate(_rows(tmp_path / 'console.db', 'runs'))
        },
    }
    assert {where: _shown(text) for where, text in reads.items()} == {where: [] for where in reads}
    graded, raised = runs[:2]
    assert (graded['status'], graded['error_type'], graded['result']['error_type']) == (
        'completed', MARK, MARK,
    )  # fmt: skip
    assert (raised['status'], raised['error_type']) == ('failed', 'sandbox_error')
    assert MARK in raised['error']
    # The two graded runs' made-up error type is counted under the mark, as in a trace.
    assert {'error_type': MARK, 'count': 2} in json.loads(reads['stats'])['error_types']
    # Run again posts the solution back, as a replay runs a trace's action: it stays whole.
    assert {run['solution'] for run in runs} == {SOLUTION}


@pytest.fixture()
def replies(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand-ins for the model and the grader: two_sum's request raises, coin_change's
    provider refuses the key, and python_sorting's reply is graded with every secret."""
    task = {name: load_environment(name).task for name in ('two_sum', 'coin_change')}

    def reply(spec: JobCreate, prompt: str) -> Reply:
        if prompt == task['two_sum']:
            raise RuntimeError(RAISED)
        if prompt == task['coin_change']:
            error = f'Anthropic AuthenticationError 401: invalid x-api-key {KEY}'
            return Reply(response={}, text='', stop_reason=None, termination='provider_error',
                         error=error)  # fmt: skip
        return Reply(response={'id': 'r'}, text='def solve(): ...', stop_reason='end_turn',
                     termination='completed')  # fmt: skip

    monkeypatch.setattr(job_runner, 'reply', reply)
    monkeypatch.setattr(DeepGym, 'run', lambda self, env, model_output: LEAKY)


def test_job_episodes_are_stored_and_read_redacted(
    client: TestClient, tmp_path: Path, replies: None
) -> None:
    environments = ['two_sum', 'coin_change', 'python_sorting']
    job = start_job(client, environments=environments, agent='anthropic-completion', model='m')
    done = wait_job(client, job['id'])

    reads = {
        'job': json.dumps(done),
        'list': client.get('/api/jobs').text,
        'rows': json.dumps(_rows(tmp_path / 'console.db', 'job_episodes')),
    }
    assert {where: _shown(text) for where, text in reads.items()} == {where: [] for where in reads}
    raised, refused, graded = done['episodes']
    assert (raised['status'], raised['error_type']) == ('failed', 'unknown_error')
    assert (refused['termination'], refused['error_type']) == ('provider_error', 'provider_error')
    assert MARK in raised['error'] and MARK in refused['error']
    assert (graded['status'], graded['error_type'], graded['error']) == ('completed', MARK, None)


class _ReadsEnvThenRaises:
    """Prints the workspace's .env, then raises naming its password alone."""

    def run(
        self, session: TracedSession, initial: Observation, *, task: str, budget: Budget
    ) -> AgentResult:
        session.step(Action(action_type='bash', content='cat .env'))
        raise SandboxError(f'gave up on {PASSWORD}')


def test_a_session_s_error_is_stored_as_its_trace_holds_it(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(job_runner, 'build_agent', lambda spec: _ReadsEnvThenRaises())
    serve_env(monkeypatch, _cli_env(files={'.env': REVEALED}))

    job = start_job(client, environments=['shell'], **CLI_JOB)
    (episode,) = wait_job(client, job['id'])['episodes']

    # Only the earlier step showed the password is one, as the trace knows.
    trace = load_trace(traces_dir() / f'{episode["trace_id"]}.jsonl')
    assert episode['error'] == trace.error == f'SandboxError: gave up on {MARK}'
    assert episode['error_type'] == 'sandbox_error'
    assert _shown(json.dumps(_rows(tmp_path / 'console.db', 'job_episodes'))) == []


def test_a_reply_s_error_is_stored_as_its_trace_holds_it(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reply(spec: JobCreate, prompt: str) -> Reply:
        arrived = {'content': [{'type': 'text', 'text': REVEALED}]}
        error = f'Stream cut after {PASSWORD}'
        return Reply(response=arrived, text=REVEALED, stop_reason=None,
                     termination='provider_error', error=error)  # fmt: skip

    monkeypatch.setattr(job_runner, 'reply', reply)

    job = start_job(client, environments=['two_sum'], agent='anthropic-completion', model='m')
    (episode,) = wait_job(client, job['id'])['episodes']

    # Only the reply's NAME=value line showed the password is one, as the trace knows.
    trace = load_trace(traces_dir() / f'{episode["trace_id"]}.jsonl')
    assert episode['error'] == trace.error == f'Stream cut after {MARK}'


def test_a_session_whose_close_raises_stores_that_error_redacted(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    close = Session.close

    def delete_fails(session: Session) -> None:
        close(session)
        raise ConnectionError(f'delete refused for {KEY}')

    monkeypatch.setattr(Session, 'close', delete_fails)
    monkeypatch.setattr(job_runner, 'build_agent', lambda spec: PricedAgent())
    serve_env(monkeypatch, _cli_env())

    job = start_job(client, environments=['shell'], **CLI_JOB)
    (episode,) = wait_job(client, job['id'])['episodes']

    # The trace ended before the delete failed, so it holds no error to store.
    assert load_trace(traces_dir() / f'{episode["trace_id"]}.jsonl').error is None
    assert (episode['status'], episode['error_type'], episode['error']) == (
        'failed', 'unknown_error', f'delete refused for {MARK}',
    )  # fmt: skip


def test_a_value_a_grade_shows_is_hidden_in_the_error_stored_with_it(tmp_path: Path) -> None:
    store = JobStore(tmp_path / 'console.db')
    spec = JobCreate(environments=['two_sum'], agent='anthropic-completion', model='m')
    job = store.create(spec, 'local')
    key = EpisodeKey(job.id, 'two_sum', 0)
    store.claim(key)

    # Only the grade's NAME=value line shows the password is one.
    store.complete(key, _result(1.0, output=REVEALED), 'completed', f'tried {PASSWORD}', 1.0)

    (episode,) = store.get(job.id).episodes
    assert episode.error == f'tried {MARK}'


def _queued(db: Path, count: int) -> list[str]:
    spec = RunSpec(environment='fizzbuzz', solution='pass', reference=True, environment_sha256='h')
    return [run.id for run in RunStore(db).create_group([spec] * count, 'local', 'local')]


def test_a_result_too_deep_to_redact_is_still_recorded_redacted(tmp_path: Path) -> None:
    deep: object = KEY
    # 254 deep: pydantic serializes the result, but not the event that holds it.
    for _ in range(254):
        deep = [deep]
    db = tmp_path / 'console.db'
    (run_id,) = _queued(db, 1)

    RunStore(db).complete(run_id, _result(1.0, output=KEY, metrics={'deep': deep}), 1.0)

    read = make_client(tmp_path).get(f'/api/runs/{run_id}').json()
    assert (read['status'], read['score'], read['passed']) == ('completed', 1.0, True)
    assert (read['result']['output'], read['result']['metrics']) == (MARK, None)
    assert _shown(json.dumps(_rows(db, 'runs'))) == []


def test_a_run_redaction_fails_on_keeps_its_verdict_and_no_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object) -> None:
        raise RuntimeError('the redactor broke')

    monkeypatch.setattr('deepgym.traces.redacted._redacted', broken)
    db = tmp_path / 'console.db'
    graded, raised = _queued(db, 2)
    store = RunStore(db)

    store.complete(graded, _result(0.5, passed=False, output='plain words', stderr=KEY), 1.0)
    store.fail(raised, 'sandbox_error', 'plain words', 1.0)

    completed, failed = store.get(graded), store.get(raised)
    assert (completed.score, completed.passed, completed.error_type) == (0.5, False, None)
    assert (completed.result.output, completed.result.stderr) == (MARK, MARK)
    assert (failed.status, failed.error_type, failed.error) == ('failed', 'sandbox_error', MARK)
