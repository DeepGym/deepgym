"""A job in the UI asks one of Anthropic's models for the most that it takes. It looks the model up
once, for all its episodes."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from deepgym.agents import Budget
from deepgym.console import job_agents, job_maximum
from deepgym.console.job_agents import build_agent, reply
from deepgym.console.job_maximum import JobMaximum
from deepgym.console.schemas import JobCreate
from tests.agents.test_computer import FakeSession
from tests.anthropic_solver import (
    ADAPTIVE,
    BETWEEN_CALLS,
    HAIKU,
    LEVELS,
    OPUS,
    OPUS_4_5,
    UP_TO_63_999,
    Ask,
    record,
    stand_in,
)
from tests.console_jobs_support import serve_env, start_job, wait_job
from tests.http_app import PASSES, App, app_env

BOTH = ('adaptive', 'enabled')
MODELS = {
    'haiku-4-5': (HAIKU, Ask(64_000, None, UP_TO_63_999)),
    'opus-4-5': (OPUS_4_5, Ask(64_000, 'high', UP_TO_63_999)),
    'sonnet-4-6': (record(128_000, (*LEVELS[:3], 'max'), BOTH), Ask(128_000, 'max', ADAPTIVE)),
    'opus-5-6': (OPUS, Ask(128_000, 'max', ADAPTIVE)),
    'up-to-high': (record(64_000, LEVELS[:3]), Ask(64_000, 'high', ADAPTIVE)),
    'more-output': (record(256_000, LEVELS), Ask(256_000, 'max', ADAPTIVE)),
    'nothing-on-its-thinking': (record(64_000, LEVELS, None), Ask(64_000, 'max', ADAPTIVE)),
    'nor-any-levels': (record(64_000, (), None), Ask(64_000, None, None)),
}
"""What Anthropic, or a gateway in its place, says of a model, and what it is asked for."""

LOOK_UPS: dict[str, Callable[[Any], Any]] = {
    'no-such-address': lambda httpx: httpx.Response(404, json={'detail': 'Not Found'}),
    'not-allowed': lambda httpx: httpx.Response(
        403, json={'type': 'error', 'error': {'type': 'permission_error', 'message': 'No.'}}
    ),
    # LiteLLM 1.116.0 answers in OpenAI's form.
    'nothing-on-the-levels': lambda httpx: httpx.Response(
        200,
        json={
            **{'id': 'test', 'object': 'model', 'created': 1677610602, 'owned_by': 'anthropic'},
            **{'mode': 'chat', 'max_input_tokens': 1_000_000, 'max_output_tokens': 128_000},
        },
    ),
    'a-page': lambda httpx: httpx.Response(200, text='<html></html>'),
}


def _passed(client: TestClient, agent: str, app: App, monkeypatch: pytest.MonkeyPatch) -> int:
    """How many of the three episodes of a job passed."""
    if agent == 'anthropic-tool':
        serve_env(monkeypatch, app_env(app.url, name='triage', final_verifier_code=PASSES))
    job = start_job(client, environments=['fizzbuzz'], agent=agent, model='test', repeats=3)
    return wait_job(client, job['id'])['passed']


@pytest.mark.parametrize('agent', ['anthropic-completion', 'anthropic-tool'])
@pytest.mark.parametrize(('model', 'most'), MODELS.values(), ids=MODELS)
def test_every_episode_asks_for_the_most_that_the_model_takes(
    model: dict,
    most: Ask,
    agent: str,
    client: TestClient,
    app: App,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = stand_in(monkeypatch, model)

    assert _passed(client, agent, app, monkeypatch) == 3

    if agent == 'anthropic-tool' and most.thinking == UP_TO_63_999:
        most = most._replace(beta=BETWEEN_CALLS)
    assert asked == [None, *[most] * 3]


@pytest.mark.parametrize('agent', ['anthropic-completion', 'anthropic-tool'])
@pytest.mark.parametrize('look_up', LOOK_UPS.values(), ids=LOOK_UPS)
def test_a_model_that_nothing_is_known_of_is_asked_for_what_most_take(
    look_up: Callable[[Any], Any],
    agent: str,
    client: TestClient,
    app: App,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A gateway need not know the look-up, and its models worked without."""
    asked = stand_in(monkeypatch, OPUS, look_up)

    assert _passed(client, agent, app, monkeypatch) == 3

    assert asked == [None, *[Ask(128_000, 'max', ADAPTIVE)] * 3]


@pytest.mark.parametrize('name', ['haiku-4-5', 'opus-4-5', 'opus-5-6'])
def test_computer_use_asks_the_same_way(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    model, most = MODELS[name]
    asked = stand_in(monkeypatch, model)
    job = JobCreate(environments=['x'], agent='anthropic-computer', model='test')
    session = FakeSession()

    agent = build_agent(job, JobMaximum('test'))
    ended = agent.run(session, session.observation, task='x', budget=Budget())

    assert ended.termination_reason == 'completed'
    assert asked == [None, most]


def test_an_agent_that_does_not_ask_anthropic_itself_looks_nothing_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Claude Code finds out on its own what its model takes."""
    asked, maximum = stand_in(monkeypatch, OPUS), JobMaximum('test')
    monkeypatch.setattr(job_agents, 'openai_reply', Mock())
    job = {'environments': ['x'], 'model': 'test'}

    reply(JobCreate(agent='openai-completion', **job), 'Say 1.', maximum)
    build_agent(JobCreate(agent='openai-tool', **job), maximum)
    build_agent(JobCreate(agent='claude-code', host_relay=True, max_seconds=60, **job), maximum)

    assert asked == []


def test_a_look_up_that_failed_for_a_moment_is_made_again(monkeypatch: pytest.MonkeyPatch) -> None:
    def look_up(httpx):
        busy = len(asked) == 1
        return httpx.Response(529 if busy else 200, json={} if busy else HAIKU)

    asked = stand_in(monkeypatch, HAIKU, look_up)

    most = {'effort': None, 'max_tokens': 64_000, 'thinking_tokens': 63_999}
    assert JobMaximum('test').anthropic() == most
    assert asked == [None, None]


def test_an_address_that_never_answers_does_not_hold_up_a_job(
    serve, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip('anthropic')
    over, waited = threading.Event(), []
    models = serve(lambda _: waited.append(over.wait(20)))
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'k-123')
    monkeypatch.setenv('ANTHROPIC_BASE_URL', models.url)
    monkeypatch.setattr(job_maximum, 'LOOK_S', 0.2)
    monkeypatch.setattr(job_maximum, 'SDK_RETRIES', 1)

    assert JobMaximum('test').anthropic() == {}  # The agents' defaults: what most models take.

    assert waited == []  # Nobody has answered it yet.
    over.set()
    assert len(models.requests) == 2
