"""``OpenAIToolAgent`` sends the whole conversation with each request, unless the server is OpenAI's
own: many others keep nothing of it. The real SDK over mock transports, with what the servers
answered."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym.agents.api import _NO_CALL
from deepgym.agents.kept_responses import RESPONSE_NOT_KEPT
from deepgym.traces import load_trace, traces_dir
from tests.agents.test_api import GET_BUG, _install, function_call, message, response
from tests.agents.test_computer import CLICK
from tests.agents.test_provider_faults import _run
from tests.http_app import App
from tests.test_screen_says_why import in_a_temporary_folder, screen  # noqa: F401

THOUGHT = {
    'type': 'reasoning',
    'id': 'rs-1',
    'summary': [],
    'content': [{'type': 'reasoning_text', 'text': 'I look at it twice.'}],
    'encrypted_content': 'made-up',
    'status': 'completed',
}
_SAID = """The log: Item with id '"other"' not found. Nothing on previous_response_id."""
TWO_CALLS = [function_call('tracker', GET_BUG, ident) for ident in ('call-1', 'call-2')]
REPLIES = [
    [THOUGHT, message(_SAID), *TWO_CALLS],
    [message('What now?')],
    [function_call('done', {}, 'call-3')],
]
REMINDER = {'role': 'user', 'content': _NO_CALL}
OPENAIS = [
    None,
    'https://api.openai.com/v1',
    'https://eu.api.openai.com/v1',
    'https://made-up.openai.azure.com/openai/v1/',
]
OTHERS = [
    'http://localhost:8000/v1',
    'https://api.openai.com.gateway.test/v1',
    'https://notopenai.com/v1',
]
_BAD = {'type': 'invalid_request_error'}
_UNREADABLE = 'The encrypted content for item rs-1 could not be verified.'
LOST = {
    'an item, OpenAI': (
        404,
        {**_BAD, 'message': "Item with id 'rs-1' not found.", 'param': 'input'},
    ),
    'a thought alone, LiteLLM 1.83.14': (
        400,
        {
            'message': 'litellm.BadRequestError: OpenAIException - {"error": {"message": "Item '
            "'rs-1' of type 'reasoning' was provided without its required following item.\"}}. "
            'Received Model Group=gpt',
            'code': '400',
        },
    ),
    'a call without its thought, LiteLLM 1.116.0': (
        400,
        {
            **_BAD,
            'message': "litellm.BadRequestError: OpenAIException - Item 'fc-1' of type "
            "'function_call' was provided without its required 'reasoning' item: 'rs-1'.",
            'param': 'input',
            'code': '400',
        },
    ),
    'a thought it cannot read, OpenAI': (
        400,
        {**_BAD, 'message': _UNREADABLE, 'code': 'invalid_encrypted_content'},
    ),
    'a thought it cannot read, LiteLLM 1.112.0': (
        400,
        {
            **_BAD,
            'message': f'litellm.BadRequestError: OpenAIException - {_UNREADABLE}',
            'code': '400',
            'provider_specific_fields': {'code': 'invalid_encrypted_content'},
        },
    ),
}
ANY_OTHER = {
    'full, vLLM 0.36.0': {
        **_BAD,
        'message': "This model's maximum context length is 8192 tokens. However, your prompt "
        'contains at least 8193 input tokens',
        'param': 'input_tokens',
    },
    'full, llama.cpp': {
        'type': 'exceed_context_size_error',
        'message': 'request (40190 tokens) exceeds the available context size (8192 tokens), try '
        'increasing it',
        'code': 400,
    },
    'two commands with one id, LiteLLM 1.80.17': {
        'message': 'AnthropicException - messages.1: `tool_use` ids must be unique',
        'code': '400',
    },
    'a quote of the model, LiteLLM 1.116.0': {
        **_BAD,
        'message': 'litellm.BadRequestError: AnthropicException - Failed to parse tool call '
        f'arguments. Received Messages={[{"role": "assistant", "content": _SAID}]}',
        'code': '400',
    },
    'a quote of the model in JSON': {
        **_BAD,
        'message': f'The prompt is too long: {json.dumps([{"content": _SAID}])}',
    },
}

Answer = Callable[[dict], tuple[int, dict]]


def _serve(monkeypatch: pytest.MonkeyPatch, address: str | None, answer: Answer) -> list[dict]:
    """The bodies of the requests that a server at *address* gets. *answer* gives the status and
    the body for each."""
    if address:
        monkeypatch.setenv('OPENAI_BASE_URL', address)
    bodies: list[dict] = []

    def respond(httpx, index):
        bodies.append(sent[index]['body'])
        status, body = answer(bodies[-1])
        return httpx.Response(status, json=body if status == 200 else {'error': body})

    sent = _install(monkeypatch, 'openai', respond)
    return bodies


def _replies(**extra: object) -> Answer:
    """The model's replies, one after the other, however often a request before was refused."""
    left = [{**response(*items), 'id': f'resp-{n}'} for n, items in enumerate(REPLIES, 1)]
    return lambda body: (200, left.pop(0) | extra)


@pytest.mark.parametrize('says', [{}, {'store': False}, {'store': True}], ids=str)
@pytest.mark.parametrize('address', OTHERS)
def test_another_server_gets_all_of_it_as_it_came(
    address: str, says: dict, app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whatever it says of its store: LiteLLM 1.112.0 repeats what its settings hold."""
    bodies = _serve(monkeypatch, address, _replies(**says))

    result, judged = _run('openai tool', app)

    assert (result.termination_reason, result.turns, judged) == ('completed', 3, True)
    first, second, third = (body['input'] for body in bodies)
    outputs = second[-2:]
    assert [(item['type'], item['call_id']) for item in outputs] == [
        ('function_call_output', 'call-1'),
        ('function_call_output', 'call-2'),
    ]
    assert second == [*first, *REPLIES[0], *outputs]
    assert third == [*second, *REPLIES[1], REMINDER]
    assert all(body['previous_response_id'] is None and 'store' not in body for body in bodies)


@pytest.mark.parametrize('address', OPENAIS)
def test_openais_own_server_gets_only_what_is_new(
    address: str | None, app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    bodies = _serve(monkeypatch, address, _replies())

    result, judged = _run('openai tool', app)

    assert (result.termination_reason, result.turns, judged) == ('completed', 3, True)
    assert [body['previous_response_id'] for body in bodies] == [None, 'resp-1', 'resp-2']
    assert [item['type'] for item in bodies[1]['input']] == ['function_call_output'] * 2
    assert bodies[2]['input'] == [REMINDER]


def _two_deployments(refusal: tuple[int, dict], *, keep: bool = True) -> Answer:
    """A gateway in front of two servers of OpenAI's: each request with items of the model's goes to
    the one that does not know them. If they *keep* their responses, the name of one finds it."""
    reply = _replies()

    def answer(body: dict) -> tuple[int, dict]:
        if not keep and body['previous_response_id']:
            return 400, {**_BAD, 'message': "Previous response with id 'resp-1' not found."}
        return refusal if any('id' in item for item in body['input']) else reply(body)

    return answer


@pytest.mark.parametrize('server', LOST)
def test_a_gateway_that_does_not_know_its_own_item_gets_the_response_by_name(
    server: str, app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    """From then on. What it refused is no turn."""
    bodies = _serve(monkeypatch, OTHERS[0], _two_deployments(LOST[server]))

    result, judged = _run('openai tool', app)

    assert (result.termination_reason, result.turns, judged) == ('completed', 3, True)
    assert [body['previous_response_id'] for body in bodies] == [None, None, 'resp-1', 'resp-2']
    assert bodies[1]['input'] == [*bodies[0]['input'], *REPLIES[0], *bodies[2]['input']]
    assert bodies[3]['input'] == [REMINDER]


def _refuses(*refusals: tuple[int, dict]) -> Answer:
    """After the model's first reply. A request too many finds no answer."""
    answers = [(200, response(*REPLIES[0])), *refusals]
    return lambda body: answers.pop(0)


@pytest.mark.parametrize('case', ANY_OTHER)
def test_any_other_refusal_of_all_of_it_is_scored(
    case: str, app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server's own words are the reason, and it is asked no second time: one that keeps
    nothing could take the name of a response, and forget the rest without a word."""
    error = ANY_OTHER[case]
    bodies = _serve(monkeypatch, OTHERS[0], _refuses((400, error)))

    result, judged = _run('openai tool', app)

    assert (result.termination_reason, judged, len(bodies)) == ('error', True, 2)
    assert result.error == f'OpenAI BadRequestError 400: {error["message"]}'


@pytest.mark.parametrize('server', LOST)
def test_a_gateway_that_refuses_the_name_in_the_same_words_is_asked_no_more(
    server: str, app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    bodies = _serve(monkeypatch, OTHERS[0], _refuses(LOST[server], LOST[server]))

    _run('openai tool', app)

    assert [body['previous_response_id'] for body in bodies] == [None, None, 'resp-1']


def test_a_model_that_is_gone_is_no_verdict(app: App, monkeypatch: pytest.MonkeyPatch) -> None:
    """The same address and model have just answered. No response is named, so none was lost."""
    gone = {**_BAD, 'message': 'The model `test` does not exist.'}
    bodies = _serve(monkeypatch, OTHERS[0], _refuses((404, gone)))

    result, judged = _run('openai tool', app)

    assert (result.termination_reason, judged, len(bodies)) == ('setup_error', False, 2)
    assert result.error == f'OpenAI NotFoundError 404: {gone["message"]}'


def test_the_computer_agent_still_names_the_response(
    app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies = [response(CLICK), {**response(message('Done.')), 'id': 'resp-2'}]
    bodies = _serve(monkeypatch, OTHERS[0], lambda body: (200, replies.pop(0)))

    assert _run('openai', app)[0].termination_reason == 'completed'
    assert [body['previous_response_id'] for body in bodies] == [None, 'resp-1']


def _gym(app: App) -> None:
    """A gym that every finished run solves, in the working folder."""
    verdict = json.dumps({'score': 1.0, 'passed': True})
    made = f'app_env({app.url!r}, final_verifier_code={f"print({verdict!r})"!r})'
    Path('gym.py').write_text(f'from tests.http_app import app_env\n\nENV = {made}\n')


def _keeps_nothing(body: dict) -> tuple[int, dict]:
    """llama.cpp, with a model that knows only what the request holds."""
    if body['previous_response_id']:
        return 400, {**_BAD, 'message': "llama.cpp does not support 'previous_response_id'."}
    held = json.dumps(body['input'])
    if 'Triage bug 1.' not in held:
        return 200, response(message('What task?'))
    acted = 'function_call_output' in held
    return 200, response(function_call(*(('done', {}) if acted else ('tracker', GET_BUG))))


def test_a_screen_solves_a_gym_with_a_server_that_keeps_nothing(
    app: App, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _gym(app)
    _serve(monkeypatch, OTHERS[0], _keeps_nothing)

    assert screen('gym.py:ENV', '--agent', 'openai-tool', '--attempts', '2') == 0

    out, err = capsys.readouterr()
    assert out.split('\t')[2:5] == ['2 valid', '0 without verdict', 'pass_rate=1.0']
    assert err == ''


@pytest.mark.parametrize('keep', [True, False], ids=['kept', 'not-kept'])
def test_a_screen_behind_a_gateway_that_does_not_know_its_own_item(
    keep: bool, app: App, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The trace holds each reply once. Nor is a refusal taken for one of the effort level."""
    _gym(app)
    lost = LOST['a thought alone, LiteLLM 1.83.14']
    bodies = _serve(monkeypatch, OTHERS[0], _two_deployments(lost, keep=keep))

    assert screen('gym.py:ENV', '--agent', 'openai-tool', '--attempts', '1') == (0 if keep else 2)

    out, err = capsys.readouterr()
    assert out.split('\t')[2:4] == [f'{int(keep)} valid', f'{int(not keep)} without verdict']
    assert err.startswith('' if keep else f'No verdict in 1 of 1 attempts: {RESPONSE_NOT_KEPT} (')
    assert [body['reasoning']['effort'] for body in bodies] == ['ultra'] * (4 if keep else 3)
    (trace,) = map(load_trace, traces_dir().glob('*.jsonl'))
    roles = [each.role for step in trace.steps for each in step.messages or ()]
    assert roles.count('assistant') == (3 if keep else 1)
