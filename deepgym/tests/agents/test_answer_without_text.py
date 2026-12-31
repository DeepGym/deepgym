"""An answer in OpenAI's form in which the model said nothing. LiteLLM sends a null as its text, up
to release 1.100, when a Claude model only calls a tool. The real SDK over mock transports, no
provider called.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from deepgym.agents import OpenAIComputerAgent, OpenAIToolAgent
from deepgym.agents.api import _NO_CALL
from deepgym.agents.base import Budget, play_episode
from deepgym.agents.completion import openai_reply
from deepgym.traces import load_trace
from tests.agents.test_api import (
    GET_BUG,
    UNLIMITED,
    _traced,
    function_call,
    message,
    openai,
    response,
    started,
)
from tests.agents.test_computer import CLICK, FakeSession
from tests.http_app import App
from tests.sdk_stubs import _sse, install

PART = {'type': 'output_text', 'annotations': []}
SILENT = {
    'null-text': {**message(''), 'content': [{**PART, 'text': None}]},
    'no-text': {**message(''), 'content': [PART]},
    'null-content': {**message(''), 'content': None},
    'no-content': {name: value for name, value in message('').items() if name != 'content'},
}
silent = pytest.mark.parametrize('silence', SILENT.values(), ids=SILENT)


@silent
def test_a_session_goes_on(
    silence: dict, app: App, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The calls beside it run, in the first answer and in a later one. An answer without a call
    gets the usual note. The trace keeps an empty final reply."""
    sent = openai(
        monkeypatch,
        response(silence, function_call('tracker', GET_BUG)),
        response(silence),
        response(silence, function_call('done', {}, 'call-2')),
    )
    with _traced(app, tmp_path / 't.jsonl') as traced:
        result, _ = play_episode(traced, OpenAIToolAgent('test'), task='Triage', budget=UNLIMITED)

    assert (result.termination_reason, result.error, result.final_text) == ('completed', None, '')
    assert [action.action_type for _, action in result.trajectory.steps] == ['tool', 'done']
    assert sent[2]['body']['input'] == [{'role': 'user', 'content': _NO_CALL}]
    trace = load_trace(tmp_path / 't.jsonl')
    replies = [
        said.content for step in trace.steps for said in step.messages if said.role == 'assistant'
    ]
    assert trace.final_reply == '' and len(replies) == 3
    assert all(json.loads(reply)['output'][0].get('content', [PART]) == [PART] for reply in replies)


@silent
def test_a_refusal_keeps_its_reason(
    silence: dict, app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LiteLLM sends a refusal of Claude as an answer that did not complete, without a word."""
    openai(monkeypatch, response(silence, status='incomplete'))
    session, initial = started(app)
    with session:
        result = OpenAIToolAgent('test').run(session, initial, task='Triage', budget=UNLIMITED)

    assert result.termination_reason == 'error'
    assert result.error == 'Response did not complete: incomplete'


@silent
def test_a_desktop_goes_on(silence: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    """Until an answer without a click, which ends the run as always."""
    openai(monkeypatch, *[response(silence, CLICK)] * 2, response(silence))
    computer = FakeSession()
    agent = OpenAIComputerAgent('test')
    result = agent.run(computer, computer.observation, task='Save it', budget=Budget())

    assert (result.termination_reason, result.error, result.final_text) == ('completed', None, '')
    clicks = [action.action_type for _, action in computer.trajectory.steps]
    assert clicks.count('click') == 2


@silent
def test_a_single_reply_is_empty(silence: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    ended = {'type': 'response.completed', 'response': response(silence)}
    install(monkeypatch, 'openai', 200, _sse([ended]))

    reply = openai_reply('test', 'Write solve().')

    assert (reply.termination, reply.error, reply.text) == ('completed', None, '')
