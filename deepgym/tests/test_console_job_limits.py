"""Console jobs' turn and spend limits and prices: which agent takes which, how a job is
refused, what each episode's agent gets, and how they are stored.

No provider is called: the SDKs answer from in-memory transports, or a fake agent drives
the session. Keys are fakes set for the test.
"""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from deepgym.agents.base import MAX_USD_PER_MILLION, Budget, TokenPrices
from deepgym.agents.providers import OpenAIMaximum
from deepgym.console import job_runner
from deepgym.console.db import connect
from deepgym.console.job_agents import build_agent, session_agent
from deepgym.console.job_maximum import JobMaximum
from deepgym.console.job_store import JobStore
from deepgym.console.schemas import JobCreate
from deepgym.traces import load_trace, traces_dir
from tests.console_jobs_support import serve_env, start_job, wait_job
from tests.http_app import App, app_env
from tests.sdk_stubs import anthropic_sse, anthropic_tool_sse, install
from tests.test_console_jobs import CLI_JOB, PASSES, SORTING, BlockingAgent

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
    monkeypatch.setattr(job_runner, 'build_agent', lambda spec, effort: agent)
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

    how = {'openai_effort': OpenAIMaximum(), 'anthropic': {}}
    harness = session_agent(kind, 'm', allow_model_credentials=True, prices=prices, **how)

    assert harness.prices == prices


def test_codex_takes_prices_without_a_spend_limit() -> None:
    spec = JobCreate(environments=['x'], **{**CLI_JOB, 'agent': 'codex'}, prices=PRICES)

    assert build_agent(spec, JobMaximum('m')).prices == TokenPrices(**PRICES)


@pytest.mark.parametrize('prices', [PRICES, None], ids=['priced', 'no prices'])
def test_the_prices_of_a_job_that_asks_once_cost_its_reply(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, prices: dict | None
) -> None:
    # The stream reports 10 input and 5 output tokens.
    install(monkeypatch, 'anthropic', 200, anthropic_sse(f'```python\n{SORTING}```'))
    body = {'environments': ['python_sorting'], 'agent': 'anthropic-completion', 'model': 'm'}

    job = start_job(client, **body, **({} if prices is None else {'prices': prices}))
    done = wait_job(client, job['id'])

    cost = None if prices is None else (10 * 3 + 5 * 15) / 1_000_000
    (episode,) = done['episodes']
    assert (done['cost_usd'], episode['cost_usd'], episode['passed']) == (cost, cost, True)
    (step,) = load_trace(traces_dir() / f'{episode["trace_id"]}.jsonl').steps
    assert step.cost_usd == cost


def rate(value: str) -> str:
    """The test prices as JSON text, *value* written as is for the input rate."""
    return json.dumps({**PRICES, 'input_per_million': 'RATE'}).replace('"RATE"', value)


@pytest.mark.parametrize(
    'prices',
    # As JSON text: JSON itself has no NaN or Infinity, so a client can send them only so.
    [rate('-1'), rate('NaN'), rate('Infinity'), rate('-Infinity'), rate('1e308'),
     rate(str(MAX_USD_PER_MILLION + 1)), rate('true'), rate('"3"'),
     json.dumps({**PRICES, 'currency': 'USD'})],
    ids=['negative', 'nan', 'infinity', 'minus infinity', '1e308', 'above the bound', 'true',
         'a number as text', 'an extra key'],
)  # fmt: skip
def test_job_prices_that_are_not_rates_are_refused_before_the_model_is_asked(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, prices: str
) -> None:
    sent = install(monkeypatch, 'anthropic', 200, anthropic_sse(f'```python\n{SORTING}```'))
    job = {'environments': ['python_sorting'], 'agent': 'anthropic-completion', 'model': 'm'}
    body = json.dumps({**job, 'prices': 'PRICES'}).replace('"PRICES"', prices)

    response = client.post('/api/jobs', content=body, headers={'Content-Type': 'application/json'})

    assert response.status_code == 422
    assert {tuple(error['loc'][:2]) for error in response.json()['detail']} == {('body', 'prices')}
    assert client.get('/api/jobs').json()['total'] == 0
    assert sent == []


RATES = [
    'input_per_million',
    'output_per_million',
    'cache_read_per_million',
    'cache_write_per_million',
]


@pytest.mark.parametrize('rate', RATES)
@pytest.mark.parametrize(
    'value', [-1, MAX_USD_PER_MILLION + 1], ids=['negative', 'above the bound']
)
def test_every_rate_outside_its_bounds_is_refused(rate: str, value: float) -> None:
    with pytest.raises(ValidationError):
        TokenPrices(**{**PRICES, rate: value})


# The docs give each rate as a number from 0 to 10,000 USD per million tokens, both ends included.
@pytest.mark.parametrize('rate', RATES)
@pytest.mark.parametrize('value', [0, MAX_USD_PER_MILLION], ids=['zero', 'the bound'])
def test_every_rate_takes_its_bounds(rate: str, value: float) -> None:
    assert getattr(TokenPrices(**{**PRICES, rate: value}), rate) == value


def test_the_bound_is_the_one_the_docs_give() -> None:
    assert MAX_USD_PER_MILLION == 10_000  # docs/agent-harnesses.md, docs/console.md, the changelog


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


def test_a_job_stored_with_a_rate_above_the_bound_still_reads(tmp_path: Path) -> None:
    path = tmp_path / 'console.db'
    store = JobStore(path)
    spec = JobCreate(environments=['two_sum'], agent='anthropic-tool', model='m', prices=PRICES)
    job = store.create(spec, 'local')
    above = MAX_USD_PER_MILLION * 2
    with connect(path) as conn:  # as a version without the bound stored it
        prices = json.dumps({**PRICES, 'input_per_million': above})
        conn.execute('UPDATE jobs SET prices = ? WHERE id = ?', (prices, job.id))

    stored = store.get(job.id)
    assert stored is not None and stored.prices is not None
    assert stored.prices.input_per_million == above
    assert [listed.id for listed in store.page(0, None).jobs] == [job.id]
