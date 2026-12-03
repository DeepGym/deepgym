"""Console jobs' turn and spend limits and prices: which agent takes which, how a job is
refused, what each episode's agent gets, and how they are stored.

No provider is called: the SDKs answer from in-memory transports, or a fake agent drives
the session. Keys are fakes set for the test.
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym.agents.base import Budget, TokenPrices
from deepgym.console import job_runner
from deepgym.console.db import connect
from deepgym.console.job_agents import build_agent, session_agent
from deepgym.console.job_store import JobStore
from deepgym.console.schemas import JobCreate
from tests.console_jobs_support import serve_env, start_job, wait_job
from tests.http_app import App, app_env
from tests.sdk_stubs import anthropic_tool_sse, install
from tests.test_console_jobs import CLI_JOB, PASSES, BlockingAgent

# No environment is named x: a job that gets past validation still queues nothing.
TOOL_JOB = {'environments': ['x'], 'agent': 'anthropic-tool', 'model': 'm'}
PRICES = {'input_per_million': 3, 'output_per_million': 15, 'cache_read_per_million': 0.3,
          'cache_write_per_million': 3.75, 'source': 'test rates'}  # fmt: skip
SPEND_LIMIT = {'max_cost_usd': 2.5, 'prices': PRICES}


def test_each_agent_lists_the_limits_a_job_can_set_for_it(client: TestClient) -> None:
    agents = client.get('/api/jobs/providers').json()['agents']

    both = ['max_turns', 'max_cost_usd']
    assert {agent['kind']: agent['limits'] for agent in agents} == {
        'anthropic-completion': [],
        'openai-completion': [],
        'anthropic-tool': both,
        'openai-tool': both,
        'claude-code': both,
        'codex': ['max_turns'],
        'anthropic-computer': both,
        'openai-computer': both,
    }


@pytest.mark.parametrize(
    'body',
    [{**TOOL_JOB, 'max_turns': 0},
     {**TOOL_JOB, 'max_turns': 2**63},  # more than SQLite stores
     {**TOOL_JOB, 'max_cost_usd': -1, 'prices': PRICES},
     {**TOOL_JOB, 'max_turn': 3}],  # a misspelled limit would be no limit
)  # fmt: skip
def test_invalid_limits_are_refused(client: TestClient, body: dict) -> None:
    assert client.post('/api/jobs', json=body).status_code == 422
    assert client.get('/api/jobs').json() == {'jobs': [], 'total': 0}


@pytest.mark.parametrize(
    ('body', 'why'),
    [({'agent': 'anthropic-completion', 'model': 'm', 'max_turns': 3},
      'anthropic-completion takes no max_turns limit'),
     ({'agent': 'openai-completion', 'model': 'm', 'max_turns': 3, **SPEND_LIMIT},
      'openai-completion takes no max_turns or max_cost_usd limit'),
     # Without prices too: the answer is the one that adding them would not change.
     ({**CLI_JOB, 'agent': 'codex', 'max_turns': 3, 'max_cost_usd': 2.5},
      'codex takes no max_cost_usd limit'),
     ({'agent': 'anthropic-completion', 'model': 'm', 'prices': PRICES},
      'anthropic-completion takes no prices: its one reply is not priced'),
     ({'agent': 'anthropic-tool', 'model': 'm', 'max_cost_usd': 1},
      'max_cost_usd needs prices: they measure the spend')],
)  # fmt: skip
def test_a_limit_or_prices_the_job_cannot_use_is_refused_with_the_reason(
    client: TestClient, body: dict, why: str
) -> None:
    response = client.post('/api/jobs', json={'environments': ['x'], **body})

    assert response.status_code == 422
    assert [error['msg'] for error in response.json()['detail']] == [f'Value error, {why}']


@pytest.mark.parametrize(
    ('limits', 'budget'),
    [({}, Budget()),
     ({'prices': PRICES}, Budget()),  # they price the usage and limit nothing
     ({'max_turns': 3, **SPEND_LIMIT}, Budget(max_turns=3, max_cost_usd=2.5))],
    ids=['none', 'prices alone', 'turns and spend'],
)  # fmt: skip
def test_a_session_agent_gets_the_limits_the_job_sets_and_no_other(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    app: App,
    limits: dict,
    budget: Budget,
) -> None:
    agent = BlockingAgent()
    agent.release.set()
    monkeypatch.setattr(job_runner, 'build_agent', lambda spec: agent)
    serve_env(monkeypatch, app_env(app.url, final_verifier_code=PASSES))

    job = start_job(
        client, environments=['triage'], agent='openai-tool', model='gpt-test', **limits
    )
    wait_job(client, job['id'])

    assert agent.budgets == [budget]


def test_a_spend_limit_of_zero_asks_the_model_nothing(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, app: App
) -> None:
    """It is refused: the agent would ask nothing and the episode would still be graded."""
    serve_env(monkeypatch, app_env(app.url, name='triage', final_verifier_code=PASSES))
    sent = install(monkeypatch, 'anthropic', 200, anthropic_tool_sse('done', {}))
    body = {'environments': ['triage'], 'agent': 'anthropic-tool', 'model': 'claude-test'}

    response = client.post('/api/jobs', json={**body, 'max_cost_usd': 0, 'prices': PRICES})

    assert response.status_code == 422
    assert response.json()['detail'][0]['loc'] == ['body', 'max_cost_usd']
    assert client.get('/api/jobs').json()['total'] == 0
    assert sent == []


@pytest.mark.parametrize(
    'kind',
    ['anthropic-tool', 'openai-tool', 'claude-code', 'codex', 'anthropic-computer',
     'openai-computer'],
)  # fmt: skip
def test_every_session_harness_is_given_the_prices(kind: str) -> None:
    prices = TokenPrices(**PRICES)

    harness = session_agent(kind, 'm', allow_model_credentials=True, prices=prices)

    assert harness.prices == prices


def test_codex_takes_prices_without_a_spend_limit() -> None:
    spec = JobCreate(environments=['x'], **{**CLI_JOB, 'agent': 'codex'}, prices=PRICES)

    assert build_agent(spec).prices == TokenPrices(**PRICES)


def test_a_job_keeps_its_limits_in_a_database_from_before_them(tmp_path: Path) -> None:
    path = tmp_path / 'console.db'
    spec = JobCreate(environments=['two_sum'], agent='anthropic-tool', model='m')
    unlimited = JobStore(path).create(spec, 'local')
    with connect(path) as conn:  # the jobs table as it was before a job took limits
        for column in ('max_turns', 'max_cost_usd', 'prices'):
            conn.execute(f'ALTER TABLE jobs DROP COLUMN {column}')
    limits = {'max_turns': 3, **SPEND_LIMIT}

    store = JobStore(path)
    limited = store.create(JobCreate.model_validate(spec.model_dump() | limits), 'local')

    kept = store.get(limited.id).model_dump()
    before = store.get(unlimited.id).model_dump()
    assert kept | limits == kept
    assert before | dict.fromkeys(limits) == before
