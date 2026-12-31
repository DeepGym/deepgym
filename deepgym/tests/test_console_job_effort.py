"""A job in the UI asks an OpenAI model for the highest effort level that it takes, and one that has
none without a level, as ``deepgym screen`` does."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym import load_environment
from deepgym.agents.providers import OpenAIMaximum
from deepgym.console import job_runner
from deepgym.console.job_agents import session_agent
from tests.agents.test_api import _install, function_call, response
from tests.agents.test_openai_effort import LEVELS, NO_LEVELS
from tests.console_client import make_client
from tests.console_jobs_support import serve_env, start_job, wait_job
from tests.http_app import App, app_env
from tests.sdk_stubs import openai_sse

PASSES = 'print(\'{"score":1.0,"passed":true}\')'
TAKES = {'up-to-high': ('high', 'medium', 'low', 'minimal'), 'without-levels': ()}


@pytest.fixture
def client(tmp_path: Path, keys: None, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """A console that runs one episode at a time, so that the order of the requests is known."""
    monkeypatch.setattr(job_runner, '_MAX_EPISODES', 1)
    with make_client(tmp_path, allow_local_exec=True) as test_client:
        yield test_client


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    """The effort of each request to a model of ``TAKES``, which else solves its task."""
    levels: list[str | None] = []
    solution = load_environment('fizzbuzz').reference_solution

    def respond(httpx, index):
        body = sent[index]['body']
        levels.append(body.get('reasoning', {}).get('effort'))
        if levels[-1] and levels[-1] not in TAKES[body['model']]:
            return httpx.Response(400, json=NO_LEVELS['words-alone'])
        if not body.get('stream'):
            return httpx.Response(200, json=response(function_call('done', {})))
        stream = {'content-type': 'text/event-stream'}
        return httpx.Response(200, headers=stream, content=openai_sse(solution))

    sent = _install(monkeypatch, 'openai', respond)
    return levels


def _passed(client: TestClient, agent: str, model: str) -> int:
    """How many of the three episodes of a job passed."""
    job = start_job(client, environments=['fizzbuzz'], agent=agent, model=model, repeats=3)
    return wait_job(client, job['id'])['passed']


@pytest.mark.parametrize('agent', ['openai-completion', 'openai-tool'])
def test_each_job_asks_its_model_in_its_own_way(
    agent: str,
    client: TestClient,
    asked: list[str | None],
    app: App,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if agent == 'openai-tool':
        serve_env(monkeypatch, app_env(app.url, name='triage', final_verifier_code=PASSES))

    assert [_passed(client, agent, model) for model in TAKES] == [3, 3]

    up_to_high = [*LEVELS[: LEVELS.index('high') + 1], 'high', 'high']
    assert asked == [*up_to_high, *LEVELS, None, None, None]


def test_computer_use_asks_the_same_way() -> None:
    effort = OpenAIMaximum()

    agent = session_agent(
        'openai-computer', 'm', allow_model_credentials=False, openai_effort=effort
    )

    assert agent.effort is effort
