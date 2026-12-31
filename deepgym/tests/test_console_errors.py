"""Errors the DeepGym UI stores or answers with. A job episode's error is stored, and logged, as
hidden as its trace would hold it: redacted with all the episode showed, whether its agent gave
the error as it stopped or raised it, or its session's close raised it once the episode was done.
An empty error type holds nothing, so it is named as 0.8.5 named it. A request that a DeepGymError
ends is answered with the error's text, redacted too. Every value here is fake."""

import json
import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym.agents.base import AgentResult, Budget, BudgetTracker, TerminationReason
from deepgym.console import app, environments, job_runner
from deepgym.console.episode_store import EpisodeStore
from deepgym.console.job_store import EpisodeKey, JobStore
from deepgym.console.run_store import RunStore
from deepgym.console.schemas import JobCreate
from deepgym.exceptions import DeepGymError, SandboxError
from deepgym.models import Action, Observation, Trajectory
from deepgym.redaction import MARK
from deepgym.session import Session
from deepgym.traces import TracedSession, load_trace, traces_dir
from tests.console_jobs_support import serve_env, start_job
from tests.sdk_stubs import FAKE_KEY
from tests.test_console_compare import _result
from tests.test_console_jobs import CLI_JOB, _cli_env
from tests.test_console_store_redaction import _finished, _logged, _queued, _rows, _shown
from tests.test_redacted_traces import PASSWORD, REVEALED


class _ReadsEnv:
    """Prints the workspace's .env, then raises *ending* if it is an exception, else stops
    for that reason, with *error* if given."""

    def __init__(self, ending: TerminationReason | Exception, error: str | None = None) -> None:
        self._ending, self._error = ending, error

    def run(
        self, session: TracedSession, initial: Observation, *, task: str, budget: Budget
    ) -> AgentResult:
        session.step(Action(action_type='bash', content='cat .env'))
        if isinstance(self._ending, Exception):
            raise self._ending
        return BudgetTracker(budget).result(session, self._ending, error=self._error)


def _episode(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agent: _ReadsEnv
) -> dict[str, object]:
    """Run *agent* as a job's one episode, on a workspace whose .env shows the password;
    return it as stored: the UI leaves out one without a verdict."""
    monkeypatch.setattr(job_runner, 'build_agent', lambda spec, effort: agent)
    serve_env(monkeypatch, _cli_env(files={'.env': REVEALED}))
    start_job(client, environments=['shell'], **CLI_JOB)
    (episode,) = _finished(tmp_path / 'console.db', 'job_episodes')
    return episode


@pytest.mark.parametrize('reason', ['provider_error', 'error'])
def test_an_agent_s_error_hides_what_an_earlier_step_showed(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reason: TerminationReason
) -> None:
    episode = _episode(client, tmp_path, monkeypatch, _ReadsEnv(reason, f'gave up on {PASSWORD}'))

    # Only the step's NAME=value line showed the password is one, as the trace knows.
    assert (episode['termination'], episode['error']) == (reason, f'gave up on {MARK}')
    assert _shown(json.dumps(_rows(tmp_path / 'console.db', 'job_episodes'))) == []


def test_a_session_s_error_is_stored_as_its_trace_holds_it(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    episode = _episode(
        client, tmp_path, monkeypatch, _ReadsEnv(SandboxError(f'gave up on {PASSWORD}'))
    )

    # Only the earlier step showed the password is one, as the trace knows.
    trace = load_trace(traces_dir() / f'{episode["trace_id"]}.jsonl')
    assert episode['error'] == trace.error == f'SandboxError: gave up on {MARK}'
    assert episode['error_type'] == 'sandbox_error'
    assert _shown(json.dumps(_rows(tmp_path / 'console.db', 'job_episodes'))) == []


def test_a_session_whose_close_raises_stores_and_logs_that_error_redacted(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    close = Session.close

    def delete_fails(session: Session) -> None:
        close(session)
        raise ConnectionError(f'delete refused for {PASSWORD}')

    monkeypatch.setattr(Session, 'close', delete_fails)
    caplog.set_level(logging.WARNING, job_runner.__name__)

    episode = _episode(client, tmp_path, monkeypatch, _ReadsEnv('completed'))

    # The trace ended before the delete failed, so it holds no error to store. Only the
    # earlier step showed the password is one, as the trace knows.
    assert load_trace(traces_dir() / f'{episode["trace_id"]}.jsonl').error is None
    assert (episode['status'], episode['error_type'], episode['error']) == (
        'failed', 'unknown_error', f'delete refused for {MARK}',
    )  # fmt: skip
    assert _shown(json.dumps(_rows(tmp_path / 'console.db', 'job_episodes'))) == []
    assert _logged(caplog, job_runner.__name__).endswith(f' failed: {episode["error"]}')


def test_an_empty_error_type_is_stored_as_verifier_error(tmp_path: Path) -> None:
    db = tmp_path / 'console.db'
    (run_id,) = _queued(db, 1)
    jobs = JobStore(db)
    spec = JobCreate(environments=['two_sum'], agent='anthropic-completion', model='m')
    key = EpisodeKey(jobs.create(spec, 'local').id, 'two_sum', 0)
    jobs.claim(key)
    empty = _result(1.0, error_type='')  # It gives no verdict, as any type but a model fault.

    RunStore(db).complete(run_id, empty, 1.0)
    jobs.complete(key, empty, 'completed', None, 1.0)
    posted = EpisodeStore(db).add(Trajectory(), empty, environment='two_sum')

    # As stored: the UI leaves out the job episode, with no verdict.
    run = RunStore(db).get(run_id).model_dump()
    stored = [run, *_rows(db, 'job_episodes'), posted.model_dump()]
    assert [(row['score'], row['passed'], row['error_type']) for row in stored] == [
        (None, None, 'verifier_error')
    ] * 3


def _failing(monkeypatch: pytest.MonkeyPatch, error: DeepGymError) -> None:
    """Make the list of traces, which shows gyms' titles, fail with *error*. Unlike the lists of
    gyms it takes no lock, so a failure here holds up no test."""

    def fail() -> None:
        raise error

    monkeypatch.setattr(environments, 'list_environments', fail)


@pytest.mark.parametrize('error', [DeepGymError, SandboxError])
def test_a_failed_request_is_answered_with_the_errors_text_redacted(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    error: type[DeepGymError],
) -> None:
    _failing(monkeypatch, error(f'The provider refused api_key={FAKE_KEY}.'))

    answer = client.get('/api/traces')

    shown = f'The provider refused api_key={MARK}.'
    assert (answer.status_code, answer.json()) == (500, {'detail': shown})
    assert _logged(caplog, app.__name__) == (f'GET /api/traces failed: {error.__name__}: {shown}')


def test_a_registry_that_does_not_read_is_named_in_the_log(
    client: TestClient, registry_cache: Path, caplog: pytest.LogCaptureFixture
) -> None:
    file = registry_cache / 'registry.json'
    file.write_text('')

    told = client.get('/api/traces').json()['detail']

    assert str(file) in told
    assert _logged(caplog, app.__name__) == f'GET /api/traces failed: DeepGymError: {told}'


def test_an_error_that_holds_half_a_character_is_answered_too(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A path does where a folder's name is not UTF-8. Compared as bytes, and not logged: a
    # report that holds one can't be sent by a pytest-xdist worker, which it would end.
    monkeypatch.setattr(app.logger, 'disabled', True)
    _failing(monkeypatch, DeepGymError('a/\udcff/registry.json'))
    safe = TestClient(client.app, headers=client.headers, raise_server_exceptions=False)

    assert safe.get('/api/traces').content == b'{"detail":"a/\\udcff/registry.json"}'
