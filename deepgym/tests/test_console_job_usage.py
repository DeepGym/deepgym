"""Console jobs' token usage and cost: on episodes, jobs and environment rows, and stored.

No provider is called: the SDKs answer from in-memory transports, or a fake agent drives
the session. Keys are fakes set for the test.
"""

import itertools
import sqlite3
from collections.abc import Sequence
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym.agents.base import AgentResult, Budget
from deepgym.console import job_runner
from deepgym.console.job_store import EpisodeKey, JobStore
from deepgym.console.schemas import JobCreate, JobDetail
from deepgym.core import DeepGym
from deepgym.exceptions import SandboxError
from deepgym.models import Action, MultiTurnEnvironment, Observation
from deepgym.session import Session
from deepgym.traces import Trace, TracedSession, Usage, load_trace, traces_dir
from deepgym.traces.schema import sum_usage
from tests.console_client import make_client
from tests.sdk_stubs import FAKE_KEY, anthropic_sse, install
from tests.test_console_jobs import CLI_JOB, NO_TOTALS, SORTING, _cli_env, _env, _start, _wait
from tests.trace_samples import crashed_trace, graded_trace

CALL = Usage(input_tokens=900, output_tokens=60, cache_read_tokens=400, reasoning_tokens=20)

PRICED = graded_trace()
"""Whole usage, every part of it with a cost."""
UNPRICED = PRICED.model_copy(update={'unattached_cost_usd': None})
NO_REASONING = PRICED.model_copy(
    update={
        'unattached_usage': PRICED.unattached_usage.model_copy(update={'reasoning_tokens': None})
    }
)
CUT = PRICED.model_copy(update={'usage_complete': False})
NO_CALL = crashed_trace()
"""Ended before any model call reported usage, with none flagged as missing."""

JOBS_BEFORE_USAGE = """
CREATE TABLE jobs (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, environments TEXT NOT NULL, agent TEXT NOT NULL,
    model TEXT NOT NULL, repeats INTEGER NOT NULL, mode TEXT NOT NULL, provider TEXT NOT NULL,
    max_seconds REAL, created_at TEXT NOT NULL, cancelled_at TEXT
);
CREATE TABLE job_episodes (
    job_id TEXT NOT NULL, environment TEXT NOT NULL, repeat INTEGER NOT NULL,
    status TEXT NOT NULL, trace_id TEXT, termination TEXT, score REAL, passed INTEGER,
    error_type TEXT, error TEXT, duration_ms REAL, started_at TEXT, finished_at TEXT,
    PRIMARY KEY (job_id, environment, repeat)
);
INSERT INTO jobs VALUES ('old', '', '["two_sum"]', 'anthropic-completion', 'm', 1, 'local',
    'local', NULL, '2026-11-30T10:00:00+00:00', NULL);
INSERT INTO job_episodes VALUES ('old', 'two_sum', 0, 'completed', 'trace0001', 'completed',
    1.0, 1, NULL, NULL, 5.0, '2026-11-30T10:00:00+00:00', '2026-11-30T10:00:05+00:00');
"""


@pytest.fixture()
def keys(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Fake provider keys, and traces written under the test's directory."""
    monkeypatch.setenv('ANTHROPIC_API_KEY', FAKE_KEY)
    monkeypatch.setenv('OPENAI_API_KEY', FAKE_KEY)
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path / 'traces'))


@pytest.fixture()
def client(tmp_path: Path, keys: None) -> TestClient:
    """Console allowed to run model output locally."""
    with make_client(tmp_path, allow_local_exec=True) as test_client:
        yield test_client


class TestUsage:
    def test_episodes_and_totals_carry_what_the_traces_counted(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        install(monkeypatch, 'anthropic', 200, anthropic_sse(f'```python\n{SORTING}```'))

        job = _start(
            client,
            environments=['python_sorting'],
            agent='anthropic-completion',
            model='m',
            repeats=2,
        )
        done = _wait(client, job['id'])

        reply = Usage(input_tokens=10, output_tokens=5)
        # No prices reach a job's agent, so its tokens have no cost.
        counted = {'usage': reply.model_dump(), 'cost_usd': None, 'usage_complete': True}
        assert all(episode | counted | {'steps': 1} == episode for episode in done['episodes'])
        totals = counted | {'usage': (reply + reply).model_dump()}
        (listed,) = client.get('/api/jobs').json()['jobs']
        (stats,) = done['environment_stats']
        assert all(row | totals == row for row in (done, listed, stats))

    def test_a_session_episode_carries_the_cost_its_trace_recorded(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(job_runner, 'build_agent', lambda spec: PricedAgent())
        _env(monkeypatch, _cli_env())

        job = _start(client, environments=['shell'], **CLI_JOB, repeats=2)
        done = _wait(client, job['id'])

        counted = {'steps': 1, 'usage': CALL.model_dump(), 'cost_usd': 0.25, 'usage_complete': True}
        assert all(episode | counted == episode for episode in done['episodes'])
        totals = {'usage': (CALL + CALL).model_dump(), 'cost_usd': 0.5, 'usage_complete': True}
        assert done | totals == done

    def test_an_episode_whose_sandbox_never_started_leaves_the_job_bill_whole(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """It asked no model anything, so it is not a gap in what the job used."""
        monkeypatch.setattr(job_runner, 'build_agent', lambda spec: PricedAgent())
        _env(monkeypatch, _cli_env())
        open_session, opened = DeepGym.session, itertools.count()

        def session(dg: DeepGym, env: MultiTurnEnvironment) -> Session:
            if next(opened) == 1:
                raise SandboxError('docker daemon not reachable')
            return open_session(dg, env)

        monkeypatch.setattr(DeepGym, 'session', session)

        job = _start(client, environments=['shell'], **CLI_JOB, repeats=2)
        done = _wait(client, job['id'])

        (failed,) = (episode for episode in done['episodes'] if episode['status'] == 'failed')
        assert failed['error'] == 'docker daemon not reachable' and failed['trace_id'] is None
        assert failed | {**NO_TOTALS, 'steps': 0, 'usage_complete': True} == failed
        bill = {'usage': CALL.model_dump(), 'cost_usd': 0.25, 'usage_complete': True}
        assert done | bill == done

    @pytest.mark.parametrize(
        ('agent_error', 'kept', 'trace_error'),
        [
            pytest.param(None, {'status': 'completed', 'passed': True, 'error': None}, None),
            pytest.param(
                'agent broke',
                {'status': 'failed', 'error_type': 'unknown_error', 'error': 'agent broke'},
                'RuntimeError: agent broke',
            ),
        ],
        ids=['graded', 'agent-raised'],
    )
    def test_a_totals_write_that_fails_costs_a_session_episode_only_its_totals(
        self,
        client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
        agent_error: str | None,
        kept: dict[str, object],
        trace_error: str | None,
    ) -> None:
        monkeypatch.setattr(JobStore, 'record_totals', _locked)
        monkeypatch.setattr(job_runner, 'build_agent', lambda spec: PricedAgent(agent_error))
        _env(monkeypatch, _cli_env())

        job = _start(client, environments=['shell'], **CLI_JOB)
        done = _wait(client, job['id'])

        (episode,) = done['episodes']
        assert episode | kept | NO_TOTALS == episode
        assert done['usage_complete'] is False
        assert load_trace(traces_dir() / f'{episode["trace_id"]}.jsonl').error == trace_error

    def test_a_totals_write_that_fails_costs_a_graded_reply_only_its_totals(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(JobStore, 'record_totals', _locked)
        install(monkeypatch, 'anthropic', 200, anthropic_sse(f'```python\n{SORTING}```'))

        job = _start(
            client, environments=['python_sorting'], agent='anthropic-completion', model='m'
        )
        done = _wait(client, job['id'])

        (episode,) = done['episodes']
        assert episode | {'status': 'completed', 'passed': True} | NO_TOTALS == episode
        assert done['usage_complete'] is False


class TestUsageStore:
    def test_an_episode_row_holds_what_its_trace_counted(self, tmp_path: Path, keys: None) -> None:
        job = _finished_job(JobStore(tmp_path / 'console.db'), (PRICED, None))

        counted, bare = job.episodes
        assert counted.usage == Usage(
            input_tokens=1330,
            output_tokens=59,
            cache_read_tokens=7250,
            cache_write_tokens=300,
            reasoning_tokens=17,
        )
        assert (counted.steps, counted.usage_complete) == (3, True)
        assert counted.cost_usd == pytest.approx(0.007)
        assert (bare.steps, bare.usage, bare.cost_usd, bare.usage_complete) == (None,) * 4

    @pytest.mark.parametrize(
        ('traces', 'complete'),
        [
            pytest.param((PRICED, PRICED), True, id='whole'),
            pytest.param((PRICED, NO_REASONING), True, id='reasoning-unknown'),
            pytest.param((PRICED, UNPRICED), True, id='cost-unknown'),
            pytest.param((PRICED, NO_CALL), True, id='no-model-call'),
            pytest.param((PRICED, CUT), False, id='call-cut'),
            pytest.param((PRICED, None), False, id='nothing-recorded'),
            pytest.param((NO_CALL, None), False, id='no-usage-at-all'),
        ],
    )
    def test_a_job_adds_its_episodes_usage_as_a_trace_adds_its_steps(
        self, tmp_path: Path, keys: None, traces: tuple[Trace | None, ...], complete: bool
    ) -> None:
        job = _finished_job(JobStore(tmp_path / 'console.db'), traces)

        counted = [trace for trace in traces if trace is not None]
        usage, cost = sum_usage((trace.usage, trace.cost_usd) for trace in counted)
        whole_bill = cost if complete else None  # a bill with a part unknown is no total
        assert (job.usage, job.usage_complete) == (usage, complete)
        assert job.cost_usd == pytest.approx(whole_bill)
        (stats,) = job.environment_stats
        assert (stats.usage, stats.cost_usd, stats.usage_complete) == (
            job.usage,
            job.cost_usd,
            complete,
        )

    def test_episodes_stored_before_usage_was_kept_read_as_unknown(
        self, tmp_path: Path, keys: None
    ) -> None:
        db = tmp_path / 'console.db'
        conn = sqlite3.connect(db)
        conn.executescript(JOBS_BEFORE_USAGE)
        conn.close()

        job = JobStore(db).get('old')

        (episode,) = job.episodes
        assert (episode.steps, episode.usage, episode.usage_complete) == (None, None, None)
        assert (job.passed, job.usage, job.cost_usd, job.usage_complete) == (1, None, None, False)


def _finished_job(store: JobStore, traces: Sequence[Trace | None]) -> JobDetail:
    """A job with one failed episode per entry of *traces*: each trace was counted before
    its episode failed, and None is an episode that failed with nothing counted."""
    spec = JobCreate(
        environments=['two_sum'], agent='anthropic-completion', model='m', repeats=len(traces)
    )
    job = store.create(spec, 'local')
    for repeat, trace in enumerate(traces):
        key = EpisodeKey(job.id, 'two_sum', repeat)
        store.claim(key)
        if trace is not None:
            store.record_totals(key, trace)
        store.fail(key, 'sandbox_error', 'boom', 1.0)
    return store.get(job.id)


def _locked(store: JobStore, key: EpisodeKey, trace: Trace) -> None:
    """Stand in for ``JobStore.record_totals`` when another writer holds the database."""
    raise sqlite3.OperationalError('database is locked')


class PricedAgent:
    """Ends each episode with one done step whose model call reported usage and a cost, then
    raises *error* if it has one."""

    def __init__(self, error: str | None = None) -> None:
        self._error = error

    def run(
        self, session: TracedSession, initial: Observation, *, task: str, budget: Budget
    ) -> AgentResult:
        session.step(Action(action_type='done'), usage=CALL, cost_usd=0.25)
        if self._error is not None:
            raise RuntimeError(self._error)
        return AgentResult(trajectory=session.trajectory, termination_reason='completed')
