"""An OpenAI model that has no effort levels is asked without one, however OpenAI or a gateway says
so, and one that lacks only the level is not."""

from collections.abc import Callable
from typing import Any

import pytest

from deepgym.agents import Budget, OpenAIComputerAgent, OpenAIToolAgent
from deepgym.agents.completion import openai_reply
from deepgym.agents.providers import SDK_RETRIES, OpenAIMaximum, openai_response, summary_refused
from tests.agents.test_api import GET_BUG, _install, function_call, message, response, started
from tests.agents.test_computer import CLICK, FakeSession
from tests.agents.test_openai_reasoning_summary import UNVERIFIED
from tests.http_app import App
from tests.sdk_stubs import openai_sse, transport

openai = pytest.importorskip('openai')


def refusal(message: str, param: str | None = None, code: str | None = None) -> dict:
    error = {'message': message, 'type': 'invalid_request_error', 'param': param, 'code': code}
    return {'error': error}


def unknown(setting: str) -> dict:
    """What OpenAI answers to a reasoning *setting* that the model doesn't have."""
    name = f'reasoning.{setting}'
    said = f"Unsupported parameter: '{name}' is not supported with this model."
    return refusal(said, name, 'unsupported_parameter')


NO_LEVELS = {
    'openai': unknown('effort'),
    'openai-whole-setting': refusal(
        "Unknown parameter: 'reasoning'.", 'reasoning', 'unknown_parameter'
    ),
    'code-alone': refusal('Bad request', 'reasoning.effort', 'unknown_parameter'),
    'no-param': refusal(unknown('effort')['error']['message'], code='unsupported_parameter'),
    'words-alone': {'error': {'message': unknown('effort')['error']['message']}},
    'azure': refusal('Unrecognized request argument supplied: reasoning_effort'),
    'litellm': refusal(
        'litellm.UnsupportedParamsError: hosted_vllm does not support parameters: '
        "['reasoning_effort'], for model=m. To drop these, set `litellm.drop_params=True`.",
        code='400',
    ),
    'litellm-model-map': refusal(
        "litellm.UnsupportedParamsError: m doesn't support `reasoning.effort` (its model cost map "
        'entry lacks `supports_reasoning`).'
    ),
    'litellm-from-openai': refusal(
        f'litellm.BadRequestError: OpenAIException - {unknown("effort")["error"]["message"]}',
        'reasoning.effort',
        '400',
    ),
    'xai': {
        'code': 'Client specified an invalid argument',
        'error': 'Model m does not support parameter reasoningEffort.',
    },
    'ollama': refusal('"m" does not support thinking'),
}

LEVELS = ['ultra', 'max', 'xhigh', 'high', 'medium', 'low', 'minimal']

SOMETHING_ELSE = {
    'the-level': refusal("Unsupported value: 'ultra' is not supported with the 'm' model."),
    'the-level-by-a-gateway': refusal('Invalid reasoning effort: ultra', 'reasoning.effort', '400'),
    'the-summary': unknown('summary'),
    'the-summary-in-words': refusal(unknown('summary')['error']['message']),
    'summaries': refusal('m does not support reasoning summaries'),
    'another-setting': refusal(
        "Unsupported parameter: 'temperature' is not supported.",
        'temperature',
        'unsupported_parameter',
    ),
    'another-setting-in-words': refusal(
        "Unsupported parameter: 'temperature' is not supported.", code='unsupported_parameter'
    ),
    'a-longer-name': refusal('Unknown parameter: reasoning_effort_budget'),
    'an-input-item': refusal(
        'Reasoning input items can only be provided to a reasoning or computer use model.', 'input'
    ),
    'words-in-the-input': refusal("Too long: Unsupported parameter: 'reasoning.effort'", 'input'),
    'thinking-in-the-input': refusal('messages.0: thinking is not allowed in a user turn'),
}


def _model(
    monkeypatch: pytest.MonkeyPatch,
    levels: dict | None,
    summary: dict | None = None,
    turns: tuple[dict, ...] = (),
    takes: str = '',
) -> list[dict | None]:
    """Stand in for a model that refuses each request with an effort but the one it *takes* by
    *levels* and each with a summary alone by *summary*, and else takes its *turns*. Return the
    reasoning setting of each request, as they come."""
    asked: list[dict | None] = []
    left = iter(turns)

    def respond(httpx, index):
        body = sent[index]['body']
        asked.append(body.get('reasoning'))
        setting = asked[-1] or {}
        lacks = 'effort' in setting and setting['effort'] != takes
        if refused := levels if lacks else summary if setting else None:
            return httpx.Response(400, json=refused)
        if body.get('stream'):
            stream = {'content-type': 'text/event-stream'}
            return httpx.Response(200, headers=stream, content=openai_sse('Saved.'))
        return httpx.Response(200, json=response(next(left, message('Saved.'))))

    sent = _install(monkeypatch, 'openai', respond)
    return asked


def _ask(effort: OpenAIMaximum, summary: bool = False) -> None:
    client = openai.OpenAI(max_retries=SDK_RETRIES)
    openai_response(client, effort, summary=summary, model='m', input='x')


def _run(kind: str, effort: OpenAIMaximum, app: App) -> str:
    """Why an agent of *kind* that asks at *effort* ended."""
    if kind == 'completion':
        return openai_reply('m', 'x', effort=effort).termination
    if kind == 'computer':
        session, budget = FakeSession(), Budget()
        agent = OpenAIComputerAgent('m', effort=effort)
        return agent.run(session, session.observation, task='x', budget=budget).termination_reason
    session, initial = started(app)
    with session:
        agent = OpenAIToolAgent('m', effort=effort)
        return agent.run(session, initial, task='x', budget=Budget()).termination_reason


AGENTS = {
    'completion': (message('Saved.'),),
    'tool': (function_call('tracker', GET_BUG), function_call('done', {}, 'call-2')),
    'computer': (CLICK, message('Saved.')),
}
"""The turns that each kind of agent is given."""


@pytest.mark.parametrize('kind', AGENTS)
def test_every_agent_works_with_a_model_without_levels(
    kind: str, app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    turns = AGENTS[kind]
    asked = _model(monkeypatch, NO_LEVELS['openai'], turns=turns)

    assert _run(kind, OpenAIMaximum(), app) == 'completed'

    assert asked == [{'effort': 'ultra'}, *(None for _ in turns)]


@pytest.mark.parametrize('kind', AGENTS)
def test_no_agent_goes_on_without_the_level_that_was_named(
    kind: str, app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _model(monkeypatch, NO_LEVELS['openai'])

    assert _run(kind, OpenAIMaximum('high'), app) == 'setup_error'

    assert asked == [{'effort': 'high'}]


@pytest.mark.parametrize('refused', NO_LEVELS.values(), ids=NO_LEVELS)
def test_a_model_without_levels_is_asked_without_one_from_then_on(
    refused: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One refusal is enough if its ``param`` names the setting, and not if only its words do."""
    asked = _model(monkeypatch, refused)
    maximum = OpenAIMaximum()

    for _ in range(3):
        _ask(maximum)

    refuses = LEVELS[:1] if "'param': 'reasoning" in str(refused) else LEVELS
    assert asked == [*({'effort': level} for level in refuses), None, None, None]
    assert (maximum.selected, maximum.no_levels) == (None, True)


def test_a_refusal_in_words_alone_is_meant_for_one_level(monkeypatch: pytest.MonkeyPatch) -> None:
    """LiteLLM 1.116.0 says this of a Mistral model at ``ultra``, and takes ``max``."""
    refused = refusal(
        "litellm.UnsupportedParamsError: mistral does not support parameters: ['reasoning_effort'],"
        " for model=m, since the Mistral API takes it only as a level such as 'high'",
        code='400',
    )
    asked = _model(monkeypatch, refused, takes='max')
    maximum = OpenAIMaximum()

    for _ in range(2):
        _ask(maximum)

    assert asked == [{'effort': 'ultra'}, {'effort': 'max'}, {'effort': 'max'}]
    assert (maximum.selected, maximum.no_levels) == ('max', False)


@pytest.mark.parametrize('refused', NO_LEVELS.values(), ids=NO_LEVELS)
def test_a_level_that_was_named_is_never_left_out(
    refused: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _model(monkeypatch, refused)
    high = OpenAIMaximum(only='high')

    for _ in range(2):
        with pytest.raises(openai.BadRequestError):
            _ask(high)

    assert asked == [{'effort': 'high'}] * 2
    assert (high.selected, high.no_levels) == (None, True)


@pytest.mark.parametrize('only', [None, 'high'])
@pytest.mark.parametrize('refused', SOMETHING_ELSE.values(), ids=SOMETHING_ELSE)
def test_another_refusal_stays_what_it_is(
    refused: dict, only: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _model(monkeypatch, refused)
    maximum = OpenAIMaximum(only)

    with pytest.raises(openai.BadRequestError):
        _ask(maximum)

    assert asked == [{'effort': only or 'ultra'}]
    assert not maximum.no_levels


def _without_levels(asked: list[dict | None]) -> Callable[..., str]:
    """The call that asks such a model, and notes each request's reasoning setting in *asked*."""
    httpx = transport('openai')
    refused = httpx.Response(400, request=httpx.Request('POST', 'https://api.invalid'))

    def create(**request: Any) -> str:
        asked.append(request.get('reasoning'))
        if asked[-1]:
            raise openai.BadRequestError('', response=refused, body=NO_LEVELS['openai']['error'])
        return 'without a level'

    return create


@pytest.mark.parametrize('only', [None, 'high'])
def test_a_model_that_answered_at_a_level_is_never_asked_without_one(only: str | None) -> None:
    """A gateway can pass the next request on to a server that doesn't know the setting. That
    attempt ends, as an answer without a level would be one of another kind."""
    maximum, asked = OpenAIMaximum(only), []
    maximum.request(lambda **_: 'at a level', model='m')

    with pytest.raises(openai.BadRequestError):
        maximum.request(_without_levels(asked), model='m')

    assert asked == [{'effort': only or 'ultra'}]
    assert (maximum.selected, maximum.no_levels) == (only or 'ultra', False)


def test_the_first_answer_decides_among_requests_sent_together() -> None:
    """The later requests name no level then, and neither does the record."""
    maximum, asked = OpenAIMaximum(), []
    create = _without_levels(asked)

    def answers_late(**_: Any) -> str:
        assert maximum.request(create, model='m') == 'without a level'
        return 'at a level'

    assert maximum.request(answers_late, model='m') == 'at a level'
    assert maximum.request(create, model='m') == 'without a level'

    assert asked == [{'effort': 'ultra'}, None, None]
    assert maximum.selected is None


@pytest.mark.parametrize('takes_a_summary', [True, False])
def test_a_summary_is_kept_unless_the_model_has_none_either(
    takes_a_summary: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _model(
        monkeypatch, NO_LEVELS['openai'], None if takes_a_summary else unknown('summary')
    )
    maximum = OpenAIMaximum()

    for _ in range(2):
        _ask(maximum, summary=True)

    summary = {'summary': 'auto'}
    then = [summary, summary] if takes_a_summary else [summary, None, None]
    assert asked == [{'effort': 'ultra', **summary}, *then]


def test_a_summary_refused_to_an_organization_is_not_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _model(monkeypatch, NO_LEVELS['openai'], UNVERIFIED)

    with pytest.raises(openai.BadRequestError) as refused:
        _ask(OpenAIMaximum(), summary=True)

    assert summary_refused(refused.value) and len(asked) == 2
