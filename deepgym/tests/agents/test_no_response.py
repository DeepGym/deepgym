"""Answers that are none of the API's, under an HTTP 200: a gateway's page, a body cut short, a
response or an event without its parts. The model writes none of that, so there is no verdict. What
the model wrote itself stays scored.

The real SDKs over mock transports, no provider called.
"""

from __future__ import annotations

import pytest

from deepgym.agents import OpenAIComputerAgent
from deepgym.agents.base import Budget
from deepgym.agents.completion import Reply, anthropic_reply, openai_reply, unanswered_result
from deepgym.agents.providers import OpenAIMaximum
from tests.agents.test_api import (
    GET_BUG,
    _install,
    function_call,
    message,
    response,
    stream,
    text,
)
from tests.agents.test_computer import CLICK, FakeSession
from tests.agents.test_provider_faults import _run
from tests.http_app import App
from tests.sdk_stubs import _sse

PAGE = '<html>Zugriff verweigert für Sie</html>'
DONE = response(message('Done.'))


@pytest.mark.parametrize('later', [False, True], ids=['first-request', 'after-a-reply'])
@pytest.mark.parametrize('kind,call', [('openai', CLICK), ('openai tool', None)])
@pytest.mark.parametrize(
    'content_type,body',
    [
        ('text/html', PAGE.encode()),
        ('text/html', PAGE.encode('iso-8859-1')),
        ('application/json', b'null'),
        ('application/json', b'[]'),
        ('application/json', b'{"id": "resp-1", "outp'),
        ('application/json', b'{"id": "\xff"}'),
        ('application/json', b''),
    ],
    ids=['page', 'latin-1-page', 'null', 'list', 'cut-short', 'no-text', 'empty'],
)
def test_an_answer_that_is_no_response_is_the_providers(
    content_type: str,
    body: bytes,
    kind: str,
    call: dict | None,
    later: bool,
    app: App,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A proxy or gateway in between answers with a page of its own, under a 200. The run ends
    as after an HTTP 500, and its record holds nothing as the model's that the model never said.
    """

    def respond(httpx, index):
        if later and index == 0:
            return httpx.Response(200, json=response(call or function_call('tracker', GET_BUG)))
        return httpx.Response(200, headers={'content-type': content_type}, content=body)

    _install(monkeypatch, 'openai', respond)
    result, judged = _run(kind, app)

    assert (result.termination_reason, judged) == ('provider_error', False)
    assert 'proxy or gateway' in (result.error or '')
    assert result.turns == 1 + later
    assert [said.role for said in result.messages].count('assistant') == later
    assert None not in (result.served_models or ())


def test_a_page_at_the_first_request_costs_the_next_attempts_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The attempts of a screen share the highest effort the model took, and a page takes any."""

    def respond(httpx, index):
        if index == 0:
            return httpx.Response(200, headers={'content-type': 'text/html'}, content=b'<html>')
        if sent[-1]['body']['reasoning']['effort'] != 'high':
            refused = {'code': 'unsupported_value', 'param': 'reasoning.effort', 'message': 'No.'}
            return httpx.Response(400, json={'error': refused})
        return httpx.Response(200, json=response(message('Saved.')))

    sent = _install(monkeypatch, 'openai', respond)
    efforts, ends = OpenAIMaximum(), []
    for _ in range(3):
        computer = FakeSession()
        agent = OpenAIComputerAgent('test', effort=efforts)
        ends.append(agent.run(computer, computer.observation, task='Save it', budget=Budget()))

    assert [end.termination_reason for end in ends] == ['provider_error', 'completed', 'completed']
    asked = [request['body']['reasoning']['effort'] for request in sent]
    assert asked == ['ultra', 'ultra', 'max', 'xhigh', 'high', 'high']


def _whole_without(part: str) -> dict:
    return {name: value for name, value in DONE.items() if name != part}


# What the API says of a reply that reached the model's maximum output.
CUT = {'status': 'incomplete', 'incomplete_details': {'reason': 'max_output_tokens'}}


@pytest.mark.parametrize('later', [False, True], ids=['first-request', 'after-a-reply'])
@pytest.mark.parametrize('kind', ['openai', 'openai tool'])
@pytest.mark.parametrize(
    'answer,lacks',
    [
        (_whole_without('id'), 'id'),
        (_whole_without('output'), 'output'),
        (_whole_without('usage'), 'usage'),
        ({**DONE, 'usage': {}}, 'usage'),
        ({**DONE, 'usage': {'prompt_tokens': 9, 'completion_tokens': 1}}, 'usage'),
        ({'status': 'completed'}, 'id and output and usage'),
    ],
    ids=['id', 'output', 'usage', 'empty-usage', 'usage-of-a-chat-API', 'all'],
)
def test_an_agent_cannot_go_on_from_a_response_without_its_parts(
    answer: dict, lacks: str, kind: str, later: bool, app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Some servers with an API like OpenAI's report no usage, for one. The record shows what came,
    so a person can see what the server left out."""

    def respond(httpx, index):
        if later and index == 0:
            call = CLICK if kind == 'openai' else function_call('tracker', GET_BUG)
            return httpx.Response(200, json=response(call))
        return httpx.Response(200, json=answer)

    _install(monkeypatch, 'openai', respond)
    result, judged = _run(kind, app)

    assert (result.termination_reason, judged) == ('provider_error', False)
    assert result.error == f'OpenAI NoResponseError: the response lacks its {lacks}'
    replies = [said.content for said in result.messages if said.role == 'assistant']
    assert len(replies) == 1 + later and '"status":"completed"' in replies[-1]
    assert ('Done.' in replies[-1]) == ('output' in answer)


def test_a_reply_cut_at_its_limit_stays_the_policys_without_a_usage(
    app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    answer = {**_whole_without('usage'), **CUT}
    _install(monkeypatch, 'openai', lambda httpx, _: httpx.Response(200, json=answer))

    result, judged = _run('openai', app)

    assert (result.termination_reason, judged) == ('error', True)


def _streamed(monkeypatch: pytest.MonkeyPatch, sdk: str, body: bytes, kind: str) -> None:
    headers = {'content-type': kind}
    _install(monkeypatch, sdk, lambda httpx, _: httpx.Response(200, headers=headers, content=body))


def _single(reply: Reply) -> tuple[str, bool]:
    """How *reply* ended, and whether it is graded."""
    judged = reply.termination == 'completed' or unanswered_result(reply).has_verdict
    return reply.termination, judged


SAID = stream(text('Done.'), stop='end_turn')


@pytest.mark.parametrize(
    'anthropic,openai,kind',
    [
        (PAGE.encode(), PAGE.encode(), 'text/html'),
        (PAGE.encode('iso-8859-1'), PAGE.encode('iso-8859-1'), 'text/html; charset=iso-8859-1'),
        (PAGE.encode('utf-16'), PAGE.encode('utf-16'), 'text/html'),
        (b'event: message_start\ndata: null\n\n', b'data: null\n\n', 'text/event-stream'),
        (SAID.replace(b'"usage"', b'"used"'), b'data: []\n\n', 'text/event-stream'),
    ],
    ids=['page', 'latin-1-page', 'utf-16-page', 'an-event-that-is-null', 'an-event-without-parts'],
)
def test_a_stream_that_is_none_of_the_apis_is_the_providers(
    anthropic: bytes, openai: bytes, kind: str, app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    _streamed(monkeypatch, 'anthropic', anthropic, kind)
    _streamed(monkeypatch, 'openai', openai, kind)

    agent, judged = _run('anthropic', app)
    ends = [_single(anthropic_reply('test', 'Say it.')), _single(openai_reply('test', 'Say it.'))]

    assert (agent.termination_reason, judged) == ('provider_error', False)
    assert ends == [('provider_error', False)] * 2


@pytest.mark.parametrize(
    'answer,ending,said',
    [
        (DONE, ('completed', True), 'Done.'),
        (_whole_without('usage'), ('completed', True), 'Done.'),
        (_whole_without('id'), ('completed', True), 'Done.'),
        (_whole_without('output'), ('provider_error', False), 'Done.'),
        ({**_whole_without('output'), **CUT}, ('output_limit', True), ''),
    ],
    ids=['whole', 'usage', 'id', 'output', 'output-of-a-cut-reply'],
)
def test_a_single_reply_needs_only_its_output(
    answer: dict, ending: tuple[str, bool], said: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty answer is not what the model gave: its text did come."""
    delta = {'type': 'response.output_text.delta', 'delta': 'Done.', 'item_id': 'm'}
    body = _sse([delta, {'type': 'response.completed', 'response': answer}])
    _streamed(monkeypatch, 'openai', body, 'text/event-stream')

    reply = openai_reply('test', 'Say it.')

    assert (_single(reply), reply.text) == (ending, said)
