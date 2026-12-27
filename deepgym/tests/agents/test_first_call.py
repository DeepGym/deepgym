"""A model call that fails before the model has said or done anything is never the policy's: no
verdict (``setup_error``). Once its first output is there, the same failure is scored.

The real SDKs over mock transports. ``test_cli_first_call.py`` has the same for the CLIs.
"""

from __future__ import annotations

import json

import pytest

from deepgym.agents import AnthropicComputerAgent, OpenAIComputerAgent
from deepgym.agents.base import Budget
from deepgym.agents.completion import anthropic_reply, openai_reply, unanswered_result
from deepgym.models import Action
from tests.agents.test_api import (
    GET_BUG,
    START,
    _install,
    function_call,
    message,
    response,
    stream,
    text,
    use,
)
from tests.agents.test_computer import CLICK, FakeSession
from tests.agents.test_provider_faults import _run
from tests.http_app import App
from tests.sdk_stubs import _sse

LEFT_CLICK = {'action': 'left_click', 'coordinate': [1, 2]}
FIRST = {
    'openai': response(CLICK),
    'openai tool': response(function_call('tracker', GET_BUG)),
    'anthropic': stream(use('computer', LEFT_CLICK)),
    'anthropic tool': stream(use('tracker', GET_BUG)),
}


@pytest.mark.parametrize('later', [False, True], ids=['first-request', 'after-a-reply'])
@pytest.mark.parametrize('kind', FIRST)
@pytest.mark.parametrize('status', [400, 404, 413, 422])
def test_an_agents_refused_request_is_scored_only_after_a_reply(
    status: int, kind: str, later: bool, app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model name that the provider does not know (404), a prompt too long for the model."""

    def respond(httpx, index):
        if later and index == 0:
            first = FIRST[kind]
            whole = {'content': first} if isinstance(first, bytes) else {'json': first}
            return httpx.Response(200, **whole)
        return httpx.Response(status, json={'error': {'type': 'x', 'message': 'No such model.'}})

    _install(monkeypatch, kind.split()[0], respond)
    result, judged = _run(kind, app)

    assert (result.termination_reason, judged) == (
        ('error', True) if later else ('setup_error', False)
    )
    assert 'No such model.' in (result.error or '')


@pytest.mark.parametrize('kind', ['openai', 'anthropic'])
def test_a_step_before_the_run_counts_as_an_output(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What the policy did earlier in the session may be why."""
    error = {'error': {'type': 'x', 'message': 'No.'}}
    _install(monkeypatch, kind, lambda httpx, _: httpx.Response(400, json=error))
    session = FakeSession()
    session.step(Action(action_type='click', x=1, y=2))
    agent = {'openai': OpenAIComputerAgent, 'anthropic': AnthropicComputerAgent}[kind]('test')

    result = agent.run(session, session.observation, task='Save it', budget=Budget())

    assert (result.termination_reason, session.abandoned) == ('error', [])


@pytest.mark.parametrize(
    'kind,empty',
    [
        ('openai tool', {'json': response()}),
        ('anthropic tool', {'content': stream(stop='end_turn')}),
    ],
)
def test_a_first_reply_without_a_word_counts_as_an_output(
    kind: str, empty: dict[str, object], app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model ended it there. The agent asks it to go on, and what fails then is scored."""
    error = {'error': {'type': 'x', 'message': 'No.'}}

    def respond(httpx, index):
        return httpx.Response(400, json=error) if index else httpx.Response(200, **empty)

    _install(monkeypatch, kind.split()[0], respond)
    result, judged = _run(kind, app)

    assert (result.termination_reason, judged) == ('error', True)


HALF = '\ud83d'  # the first half of an emoji, which UTF-8 can't hold
UNRECORDABLE = {
    'openai': json.dumps(response(message(HALF))).encode(),
    'openai tool': json.dumps(response(function_call('tracker', HALF))).encode(),
    'anthropic': stream(text(HALF), stop='end_turn'),
    'anthropic tool': stream(use(HALF, {})),
}


@pytest.mark.parametrize('kind', UNRECORDABLE)
def test_a_first_reply_that_cannot_be_recorded_is_scored(
    kind: str, app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model wrote it, so what comes of it is the model's own."""
    sdk = kind.split()[0]
    headers = {'content-type': 'text/event-stream' if sdk == 'anthropic' else 'application/json'}
    body = UNRECORDABLE[kind]
    _install(monkeypatch, sdk, lambda httpx, _: httpx.Response(200, headers=headers, content=body))

    result, judged = _run(kind, app)

    assert (result.termination_reason, judged) == ('error', True)


BLOCKED = {'type': 'invalid_request_error', 'message': 'Output blocked by content filtering policy'}


@pytest.mark.parametrize('streamed', [False, True], ids=['http-400', 'in-a-stream'])
def test_a_first_reply_that_the_filter_held_back_is_scored(
    streamed: bool, app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Anthropic says so as it says that a request is bad, but there was an output."""
    error = {'type': 'error', 'error': BLOCKED}
    headers = {'content-type': 'text/event-stream'}

    def respond(httpx, _):
        if streamed:
            return httpx.Response(200, headers=headers, content=_sse([START, error]))
        return httpx.Response(400, json=error)

    _install(monkeypatch, 'anthropic', respond)

    for kind in ('anthropic', 'anthropic tool'):
        result, judged = _run(kind, app)
        assert (result.termination_reason, judged) == ('error', True)
    reply = anthropic_reply('test', 'Say it.')
    assert (reply.termination, unanswered_result(reply).has_verdict) == ('error', True)


BEGUN = {
    'anthropic': [
        {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}},
        {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'I'}},
    ],
    'openai': [{'type': 'response.output_text.delta', 'delta': 'I', 'item_id': 'm'}],
}


@pytest.mark.parametrize('begun', [False, True], ids=['nothing-came', 'its-text-began'])
def test_a_stream_that_fails_is_scored_only_once_the_reply_began(
    begun: bool, app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = {'type': 'error', 'error': {'type': 'invalid_request_error', 'message': 'Too long.'}}
    for sdk, start in (('anthropic', [START]), ('openai', [])):
        body = _sse([*start, *(BEGUN[sdk] if begun else []), error])
        headers = {'content-type': 'text/event-stream'}
        _install(
            monkeypatch,
            sdk,
            lambda httpx, _, body=body: httpx.Response(200, headers=headers, content=body),
        )
    ending = ('error', True) if begun else ('setup_error', False)

    for kind in ('anthropic', 'anthropic tool'):
        result, judged = _run(kind, app)
        assert (result.termination_reason, judged) == ending
    for reply in (anthropic_reply('test', 'Say it.'), openai_reply('test', 'Say it.')):
        assert (reply.termination, unanswered_result(reply).has_verdict) == ending
