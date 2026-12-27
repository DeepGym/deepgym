"""The OpenAI agents' opt-in reasoning summary: asked for only when switched on, kept in the
trace, and a refusal of it (an organization OpenAI has not verified) is no verdict."""

from types import SimpleNamespace

import pytest

from deepgym.agents import OpenAIToolAgent
from deepgym.agents.base import AgentResult, Budget
from deepgym.agents.computer import OpenAIComputerAgent
from deepgym.agents.providers import OpenAIMaximum, openai_response
from tests.agents.test_api import (
    GET_BUG,
    _install,
    function_call,
    message,
    openai,
    response,
    started,
)
from tests.agents.test_computer import CLICK, FakeSession
from tests.http_app import App

UNVERIFIED = {
    'error': {
        'message': 'Your organization must be verified to generate reasoning summaries.',
        'type': 'invalid_request_error',
        'param': 'reasoning.summary',
        'code': 'unsupported_value',
    }
}
"""What OpenAI answers, with a 400, to a summary an unverified organization asks for."""


def _run(kind: str, app: App, summary: bool) -> tuple[AgentResult, list[tuple[str, str]]]:
    """Run an OpenAI agent of *kind* with the switch at *summary*; return its result and the
    endings its session was abandoned with."""
    if kind == 'computer':
        session = FakeSession()
        result = OpenAIComputerAgent('test', reasoning_summary=summary).run(
            session, session.observation, task='Save it', budget=Budget()
        )
        return result, session.abandoned
    tool_session, initial = started(app)
    with tool_session:
        result = OpenAIToolAgent('test', reasoning_summary=summary).run(
            tool_session, initial, task='Triage', budget=Budget()
        )
    return result, []


@pytest.mark.parametrize('kind', ['computer', 'tool'])
@pytest.mark.parametrize('summary', [False, True], ids=['off', 'on'])
def test_a_summary_is_asked_for_only_when_switched_on(
    kind: str, summary: bool, app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    done = function_call('done', {}, 'call-2') if kind == 'tool' else message('Saved.')
    sent = openai(monkeypatch, response(message('Saved.'), done))

    result, _ = _run(kind, app, summary)

    assert result.termination_reason == 'completed'
    asked = {'summary': 'auto'} if summary else {}
    assert sent[0]['body']['reasoning'] == {'effort': 'max', **asked}


def test_the_summary_is_kept_in_the_trace_messages(
    app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    thought = {
        'type': 'reasoning',
        'id': 'rs-1',
        'summary': [{'type': 'summary_text', 'text': 'The form saves on Ctrl+S.'}],
    }
    openai(monkeypatch, response(thought, message('Saved.')))

    result, _ = _run('computer', app, summary=True)

    replies = [m.content for m in result.messages if m.role == 'assistant']
    assert any('The form saves on Ctrl+S.' in reply for reply in replies)


@pytest.mark.parametrize('kind', ['computer', 'tool'])
@pytest.mark.parametrize(
    ('summary', 'ending'), [(True, 'setup_error'), (False, 'error')], ids=['on', 'off']
)
def test_a_refused_summary_is_no_verdict_and_only_when_one_was_asked_for(
    kind: str, summary: bool, ending: str, app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = response(function_call('tracker', GET_BUG) if kind == 'tool' else CLICK)

    def respond(httpx, index):  # behind a reply, as the first request says nothing of the policy
        return httpx.Response(400, json=UNVERIFIED) if index else httpx.Response(200, json=first)

    _install(monkeypatch, 'openai', respond)
    result, abandoned = _run(kind, app, summary)

    # Asked for, the refusal is the harness's setting: no verdict, never a scored error.
    assert result.termination_reason == ending
    assert 'BadRequestError 400' in (result.error or '')
    if kind == 'computer':
        assert [reason for reason, _ in abandoned] == (['setup_error'] if summary else [])


def test_the_highest_effort_is_asked_with_the_summary_too() -> None:
    sent: list[dict] = []
    maximum = OpenAIMaximum()

    for _ in range(2):  # the first finds the effort, the second reuses it
        openai_response(
            SimpleNamespace(responses=SimpleNamespace(create=lambda **kw: sent.append(kw))),
            maximum,
            summary=True,
            model='m',
        )

    assert [kwargs['reasoning'] for kwargs in sent] == [{'effort': 'ultra', 'summary': 'auto'}] * 2


def test_a_policy_400_that_mentions_a_summary_after_a_click_stays_a_scored_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    click = {
        'type': 'computer_call',
        'id': 'cu-1',
        'call_id': 'call-1',
        'action': {'type': 'click', 'x': 1, 'y': 2, 'button': 'left'},
        'pending_safety_checks': [],
        'status': 'completed',
    }
    refused = {'error': {**UNVERIFIED['error'], 'param': 'input'}}  # not the summary's field

    def respond(httpx, index):
        if index == 0:
            return httpx.Response(200, json={**response(click), 'id': 'resp-1'})
        return httpx.Response(400, json=refused)

    _install(monkeypatch, 'openai', respond)
    session = FakeSession()

    result = OpenAIComputerAgent('test', reasoning_summary=True).run(
        session, session.observation, task='Save it', budget=Budget()
    )

    assert [action.action_type for _, action in result.trajectory.steps] == ['click']
    assert (result.termination_reason, session.abandoned) == ('error', [])
