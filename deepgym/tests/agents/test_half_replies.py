"""Half a character in a model's reply, such as half an emoji, doesn't end an API agent's run:
U+FFFD takes its place, in the messages, in what goes back to the model and in the closing words.
An emoji that the stream cut in two is one again.

The real SDKs over mock transports.
"""

from __future__ import annotations

import json

import pytest

from tests.agents.test_api import (
    GET_BUG,
    _install,
    function_call,
    message,
    response,
    stream,
    text,
    thinking,
    use,
)
from tests.agents.test_computer import CLICK
from tests.agents.test_first_call import LEFT_CLICK
from tests.agents.test_provider_faults import _run
from tests.http_app import App

HALF, WHOLE = '\ud83d', '\N{REPLACEMENT CHARACTER}'
CUT, EMOJI = '\ud83d\ude00', '\N{GRINNING FACE}'
REPLIES = {
    'openai': (response(message(f'I look {HALF}'), CLICK), response(message(f'Done {HALF}'))),
    'openai tool': (
        response(message(f'I look {HALF}'), function_call('tracker', GET_BUG)),
        response(message(f'Done {HALF}'), function_call('done', {})),
    ),
    'anthropic': (
        stream(thinking(f'Hm {CUT}'), text(f'I look {HALF}'), use('computer', LEFT_CLICK)),
        stream(text(f'Done {HALF}'), stop='end_turn'),
    ),
    'anthropic tool': (
        stream(thinking(f'Hm {CUT}'), text(f'I look {HALF}'), use('tracker', GET_BUG)),
        stream(text(f'Done {HALF}'), use('done', {})),
    ),
}
GRADED, NO_VERDICT = ('error', True), ('provider_error', False)


def _answer(
    monkeypatch: pytest.MonkeyPatch, kind: str, *replies: dict | bytes, status: int = 200
) -> list:
    """Let the provider of *kind* give *replies* in turn; return the requests it gets."""
    sdk = kind.split()[0]
    headers = {'content-type': 'text/event-stream' if sdk == 'anthropic' else 'application/json'}
    bodies = [body if isinstance(body, bytes) else json.dumps(body).encode() for body in replies]
    return _install(
        monkeypatch,
        sdk,
        lambda httpx, index: httpx.Response(status, headers=headers, content=bodies[index]),
    )


@pytest.mark.parametrize('kind', REPLIES)
def test_a_run_goes_on_after_half_a_character(
    kind: str, app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent = _answer(monkeypatch, kind, *REPLIES[kind])

    result, _ = _run(kind, app)

    assert (result.termination_reason, result.final_text) == ('completed', f'Done {WHOLE}')
    taken = [action.action_type for _, action in result.trajectory.steps]
    assert taken == (['tool', 'done'] if kind.endswith('tool') else ['click'])
    first, last = (said.content for said in result.messages if said.role == 'assistant')
    assert f'I look {WHOLE}' in first and f'Done {WHOLE}' in last
    if kind.startswith('anthropic'):  # OpenAI keeps the conversation itself
        signed, said, _ = sent[1]['body']['messages'][1]['content']
        assert (signed, said['text']) == (thinking(f'Hm {EMOJI}'), f'I look {WHOLE}')


@pytest.mark.parametrize('kind', ['openai tool', 'anthropic tool'])
def test_a_call_with_half_a_character_in_its_name_is_rejected(
    kind: str, app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = {
        'openai tool': response(function_call(f'tracker{HALF}', GET_BUG)),
        'anthropic tool': stream(use(f'tracker{HALF}', GET_BUG)),
    }
    sent = _answer(monkeypatch, kind, calls[kind], REPLIES[kind][1])

    result, _ = _run(kind, app)

    assert (result.termination_reason, app.requests) == ('completed', [])
    assert f"No tool named 'tracker{WHOLE}'" in json.dumps(sent[1]['body'], ensure_ascii=False)


@pytest.mark.parametrize(
    'begun', [text(f'I look {HALF}'), thinking(f'Hm {HALF}')], ids=['text', 'thinking']
)
@pytest.mark.parametrize('kind', ['anthropic', 'anthropic tool'])
def test_a_stream_that_breaks_off_inside_a_character_is_the_providers(
    kind: str, begun: dict[str, str], app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    _answer(monkeypatch, kind, stream(begun, finished=False))

    result, judged = _run(kind, app)

    assert (result.termination_reason, judged) == NO_VERDICT


@pytest.mark.parametrize(
    ('halves', 'ending'),
    [(CUT, NO_VERDICT), (r'\ud83d', GRADED)],
    ids=['cut-by-the-stream', 'written-by-the-model'],
)
@pytest.mark.parametrize('kind', ['anthropic', 'anthropic tool'])
def test_only_what_the_stream_did_to_a_calls_input_costs_the_verdict(
    kind: str, halves: str, ending: tuple[str, bool], app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Anthropic's SDK can read neither. What the model writes is an escape in the input's JSON, so
    it can't turn a 0 into no verdict."""
    call = use('computer', f'{{"action": "type", "text": "{halves}"}}')
    _answer(monkeypatch, kind, stream(call), REPLIES[kind][1])

    result, judged = _run(kind, app)

    assert (result.termination_reason, judged) == ending


@pytest.mark.parametrize('kind', REPLIES)
def test_an_error_text_holds_no_half_a_character(
    kind: str, app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trace can't store one, so grading a traced run raised."""
    refused = {'error': {'type': 'invalid_request_error', 'message': f'No {HALF}.'}}
    _answer(monkeypatch, kind, refused, status=400)

    result, judged = _run(kind, app)

    assert (result.termination_reason, judged) == ('setup_error', False)
    assert result.error.endswith(f'BadRequestError 400: No {WHOLE}.')
