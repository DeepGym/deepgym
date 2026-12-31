"""Runs and job episodes are stored redacted, as a trace holds the same output: a run's
result and error, a job episode's grade and error. No read of them shows a secret, nor does
the log of a failed run or episode, a run redaction fails on is still recorded with its
verdict, and a run's solution is kept whole, as a trace keeps the graded code. Every key
here is fake."""

import json
import logging
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym import DeepGym
from deepgym.agents.completion import Reply
from deepgym.console import job_runner, runner
from deepgym.console.job_store import EpisodeKey, JobStore
from deepgym.console.run_store import RunStore
from deepgym.console.schemas import JobCreate, RunSpec
from deepgym.exceptions import SandboxError
from deepgym.models import CaseResult, Environment, RunResult
from deepgym.redaction import MARK
from deepgym.registry import load_environment
from deepgym.traces import load_trace, traces_dir
from deepgym.traces.completion import single_turn_prompt
from tests.agents.test_cli_found_when_hidden import GITHUB
from tests.agents.test_trace_redaction import KEY
from tests.console_client import make_client
from tests.console_jobs_support import start_job
from tests.test_console_compare import _result
from tests.test_console_jobs import _wait_until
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

JUDGED = LEAKY.model_copy(update={'error_type': None})
"""The same grade with no error type: a judged 0, which the UI shows."""

RAISED = f'The sandbox said:\n{REVEALED}and {AWS}{GITHUB}'
SOLUTION = f'TOKEN = "{KEY}"\n'


def _shown(text: str) -> list[str]:
    return [secret for secret in SECRETS if secret in text]


def _rows(db: Path, table: str) -> list[dict[str, object]]:
    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute(f'SELECT * FROM {table}')]


def _finished(db: Path, table: str) -> list[dict[str, object]]:
    """Every row of *table*, runs or job_episodes, once none is queued or running. The UI
    leaves out a run or episode without a verdict, so a test of how one is stored reads it
    here."""
    _wait_until(
        lambda: not {row['status'] for row in _rows(db, table)} & {'queued', 'running'},
        timeout_s=60,
    )
    return _rows(db, table)


def _logged(caplog: pytest.LogCaptureFixture, name: str) -> str:
    """The one message logger *name* gave, with no traceback, and no secret in any line
    logged: either would show the raw exception. A runner logs once the row is stored: wait
    for it."""
    _wait_until(lambda: any(record.name == name for record in caplog.records))
    (logged,) = (record for record in caplog.records if record.name == name)
    assert logged.exc_info is None and _shown(caplog.text) == []
    return logged.getMessage()


def _grade_or_raise(self: DeepGym, env: Environment, model_output: str) -> RunResult:
    """Stand-in for ``dg.run``: two_sum is graded with every secret, python_sorting too but
    with no verdict, anything else raises."""
    grades = {'two_sum': JUDGED, 'python_sorting': LEAKY}
    if env.name not in grades:
        raise SandboxError(RAISED)
    return grades[env.name]


@pytest.fixture()
def runs_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """A console whose runs are graded by :func:`_grade_or_raise`."""
    monkeypatch.setattr(DeepGym, 'run', _grade_or_raise)
    with make_client(tmp_path, allow_local_exec=True) as client:
        yield client


def test_runs_are_stored_and_read_redacted_with_their_solution_whole(
    runs_client: TestClient, tmp_path: Path
) -> None:
    environments = ['two_sum', 'python_sorting', 'string_manipulation']
    body = {'environments': environments, 'solution': SOLUTION, 'mode': 'local'}
    groups = [runs_client.post('/api/runs', json=body).json() for _ in range(2)]
    rows = _finished(tmp_path / 'console.db', 'runs')
    # Read as stored: the UI shows only the two judged two_sum runs.
    store = RunStore(tmp_path / 'console.db')
    runs = [store.get(run['id']).model_dump(mode='json') for group in groups for run in group]

    a, b = (group[0]['group_id'] for group in groups)
    reads = {
        'list': runs_client.get('/api/runs').text,
        'stats': runs_client.get('/api/runs/stats').text,
        'attempts': runs_client.get('/api/attempts').text,
        'compare': runs_client.get(f'/api/runs/compare?a={a}&b={b}').text,
        **{f'run {n}': json.dumps(run | {'solution': None}) for n, run in enumerate(runs)},
        **{f'row {n}': json.dumps(row | {'solution': None}) for n, row in enumerate(rows)},
    }
    assert {where: _shown(text) for where, text in reads.items()} == {where: [] for where in reads}
    judged, unjudged, raised = runs[:3]
    assert json.loads(reads['list'])['total'] == 2
    assert runs_client.get(f'/api/runs/{judged["id"]}').json() == judged
    assert (unjudged['status'], unjudged['error_type'], unjudged['result']['error_type']) == (
        'completed', MARK, MARK,
    )  # fmt: skip
    assert (raised['status'], raised['error_type']) == ('failed', 'sandbox_error')
    assert MARK in raised['error']
    # Run again posts the solution back, as a replay runs a trace's action: it stays whole.
    assert {run['solution'] for run in runs} == {SOLUTION}


def test_a_failed_run_logs_its_error_as_stored(
    runs_client: TestClient, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, runner.__name__)
    body = {'environments': ['coin_change'], 'mode': 'local'}
    (run,) = runs_client.post('/api/runs', json=body).json()
    (failed,) = _finished(tmp_path / 'console.db', 'runs')

    assert _logged(caplog, runner.__name__) == f'Run {run["id"]} failed: {failed["error"]}'
    assert _shown(failed['error']) == [] and MARK in failed['error']


@pytest.fixture()
def replies(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand-ins for the model and the grader: two_sum's request raises, coin_change's
    provider refuses the key, and python_sorting's reply is graded with every secret."""
    sent = {name: single_turn_prompt(load_environment(name)) for name in ('two_sum', 'coin_change')}

    def reply(spec: JobCreate, prompt: str, effort: object) -> Reply:
        if prompt == sent['two_sum']:
            raise RuntimeError(RAISED)
        if prompt == sent['coin_change']:
            error = f'Anthropic AuthenticationError 401: invalid x-api-key {KEY}'
            return Reply(response={}, text='', stop_reason=None, termination='provider_error',
                         error=error)  # fmt: skip
        return Reply(response={'id': 'r'}, text='def solve(): ...', stop_reason='end_turn',
                     termination='completed')  # fmt: skip

    monkeypatch.setattr(job_runner, 'reply', reply)
    monkeypatch.setattr(DeepGym, 'run', lambda self, env, model_output: LEAKY)


def test_job_episodes_are_stored_and_read_redacted(
    client: TestClient, tmp_path: Path, replies: None, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, job_runner.__name__)
    environments = ['two_sum', 'coin_change', 'python_sorting']
    start_job(client, environments=environments, agent='anthropic-completion', model='m')
    # None has a verdict, so the UI leaves the job out: read the episodes as stored.
    rows = {row['environment']: row for row in _finished(tmp_path / 'console.db', 'job_episodes')}

    assert _shown(json.dumps(rows)) == []
    raised, refused, graded = (rows[name] for name in environments)
    assert (raised['status'], raised['error_type']) == ('failed', 'unknown_error')
    assert (refused['termination'], refused['error_type']) == ('provider_error', 'provider_error')
    assert MARK in raised['error'] and MARK in refused['error']
    assert (graded['status'], graded['error_type'], graded['error']) == ('completed', MARK, None)
    assert _logged(caplog, job_runner.__name__).endswith(f' failed: {raised["error"]}')


def test_a_reply_s_error_is_stored_as_its_trace_holds_it(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reply(spec: JobCreate, prompt: str, effort: object) -> Reply:
        arrived = {'content': [{'type': 'text', 'text': REVEALED}]}
        error = f'Stream cut after {PASSWORD}'
        return Reply(response=arrived, text=REVEALED, stop_reason=None,
                     termination='provider_error', error=error)  # fmt: skip

    monkeypatch.setattr(job_runner, 'reply', reply)

    start_job(client, environments=['two_sum'], agent='anthropic-completion', model='m')
    # A provider error has no verdict, so the UI leaves the episode out: read it as stored.
    (episode,) = _finished(tmp_path / 'console.db', 'job_episodes')

    # Only the reply's NAME=value line showed the password is one, as the trace knows.
    trace = load_trace(traces_dir() / f'{episode["trace_id"]}.jsonl')
    assert episode['error'] == trace.error == f'Stream cut after {MARK}'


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
