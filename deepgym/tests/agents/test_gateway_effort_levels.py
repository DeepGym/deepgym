"""vLLM, SGLang, LiteLLM, Ollama, FastAPI and OpenRouter refuse an effort level in words of their
own. The model is asked for the next lower one then, and after any other refusal at most for
``max``."""

import json

import pytest

from deepgym.agents.providers import SDK_RETRIES, OpenAIMaximum
from tests.agents.gateway_refusals import ADDRESS, REFUSED
from tests.agents.other_refusals import NAMED, UNCLEAR
from tests.agents.test_api import _install, message, response
from tests.agents.test_openai_effort import LEVELS, _ask, openai, refusal
from tests.sdk_stubs import BLOCK_CODES


def _server(
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    refused: dict,
    takes: str | None = None,
    known: dict | None = None,
) -> list[str | None]:
    """Stand in for a server that answers *refused* to each level above the one that it *takes*, if
    any, or *known* to each but the two that few servers know. Return the level of each request, as
    they come."""
    asked: list[str | None] = []
    lacks = LEVELS[: LEVELS.index(takes)] if takes else LEVELS

    def respond(httpx, index):
        level = sent[index]['body'].get('reasoning', {}).get('effort')
        asked.append(level)
        if level not in lacks:
            return httpx.Response(200, json=response(message('Saved.')))
        body = refused if known is None or level in ('ultra', 'minimal') else known
        return httpx.Response(status, content=json.dumps(body).replace('ultra', level))

    monkeypatch.setenv('OPENAI_BASE_URL', ADDRESS)
    sent = _install(monkeypatch, 'openai', respond)
    return asked


@pytest.mark.parametrize(('takes', 'status', 'refused'), REFUSED.values(), ids=REFUSED)
def test_the_next_lower_level_is_asked_for_and_kept(
    takes: str, status: int, refused: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _server(monkeypatch, status, refused, takes)
    maximum = OpenAIMaximum()

    for _ in range(2):
        _ask(maximum)

    assert asked == [*LEVELS[: LEVELS.index(takes) + 1], takes]
    assert (maximum.selected, maximum.no_levels) == (takes, False)


@pytest.mark.parametrize(('takes', 'status', 'refused'), REFUSED.values(), ids=REFUSED)
def test_a_level_that_was_named_is_never_lowered(
    takes: str, status: int, refused: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    named = LEVELS[LEVELS.index(takes) - 1]
    asked = _server(monkeypatch, status, refused, takes)

    with pytest.raises(openai.APIStatusError):
        _ask(OpenAIMaximum(named))

    assert asked == [named]


@pytest.mark.parametrize(
    ('known', 'then'),
    [
        # SGLang 1.0.1, serving_chat.py, when the server was started with thinking switched off
        ("Conflicting thinking settings: enable_thinking=False with reasoning_effort='ultra'", []),
        # Ollama 0.32.0
        ('"m" does not support thinking', [None, None]),
    ],
    ids=['another-reason', 'no-such-setting'],
)
def test_one_that_takes_no_level_is_asked_without_only_if_it_says_that_it_has_none(
    known: str, then: list[None], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The error is what the server says of a level that it knows."""
    _, status, refused = REFUSED['ollama-0.32']
    asked = _server(monkeypatch, status, refused, known=refusal(known))
    maximum = OpenAIMaximum()

    if then:
        for _ in then:
            _ask(maximum)
    else:
        with pytest.raises(openai.BadRequestError, match="Conflicting .*='high'"):
            _ask(maximum)

    assert asked == [*LEVELS, *then]
    assert (maximum.selected, maximum.no_levels) == (None, bool(then))


def test_the_last_refusal_is_the_error_once_a_level_was_taken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A gateway can pass the next request on to a server that takes none."""
    _, status, refused = REFUSED['litellm-claude']
    asked = _server(monkeypatch, status, refused)
    maximum = OpenAIMaximum()
    maximum.request(lambda **_: 'at a level', model='m')

    with pytest.raises(openai.BadRequestError, match="Invalid reasoning_effort: 'minimal'"):
        _ask(maximum)

    assert asked == LEVELS
    assert (maximum.selected, maximum.no_levels) == ('ultra', False)


@pytest.mark.parametrize(('status', 'refused'), NAMED.values(), ids=NAMED)
def test_a_refusal_of_something_else_is_an_error_after_one_request(
    status: int, refused: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _server(monkeypatch, status, refused)

    _is_an_error(refused, asked)

    assert asked == ['ultra']


@pytest.mark.parametrize(('status', 'refused'), UNCLEAR.values(), ids=UNCLEAR)
def test_one_that_does_not_say_what_is_wrong_is_an_error_at_max(
    status: int, refused: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _server(monkeypatch, status, refused)

    _is_an_error(refused, asked)

    assert asked == ['ultra', 'max']


def _is_an_error(refused: dict, asked: list[str | None]) -> None:
    """A request ends with *refused*, and nothing is known of the model."""
    maximum = OpenAIMaximum()

    with pytest.raises(openai.APIStatusError) as error:
        _ask(maximum)

    assert error.value.body == json.loads(json.dumps(refused).replace('ultra', asked[-1]))['error']
    assert (maximum.selected, maximum.no_levels) == (None, False)


@pytest.mark.parametrize(
    'refused',
    [REFUSED['openrouter'][2], refusal("m does not support parameters: reasoning_effort='ultra'")],
    ids=['unclear', 'no-such-setting'],
)
def test_only_a_refused_level_is_lowered_once_the_model_answered_at_ultra(
    refused: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _server(monkeypatch, 400, refused)
    maximum = OpenAIMaximum()
    maximum.request(lambda **_: 'at a level', model='m')

    with pytest.raises(openai.BadRequestError):
        _ask(maximum)

    assert (asked, maximum.selected) == (['ultra'], 'ultra')


def test_one_whose_refusal_comes_late_is_still_asked_at_max(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The SDK can hold a request back after a 429, until another attempt was answered at max."""
    _, status, refused = REFUSED['openrouter']
    asked = _server(monkeypatch, status, refused, 'max')
    maximum = OpenAIMaximum()

    def held_back(reasoning: dict, **_: object) -> None:
        if reasoning['effort'] == 'ultra':
            _ask(maximum)
        openai.OpenAI(max_retries=SDK_RETRIES).responses.create(reasoning=reasoning)

    maximum.request(held_back, model='m')

    assert asked == ['ultra', 'max'] * 2


@pytest.mark.parametrize(
    ('host', 'said'),
    [
        ('api.openai.com', 'The server had an error while processing your request'),
        ('eu.api.openai.com', 'Unmapped reasoning effort: ultra'),
    ],
)
def test_an_outage_at_openai_lowers_no_level(
    host: str, said: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    outage = refusal(said)
    asked = _server(monkeypatch, 500, outage, 'max')
    monkeypatch.setenv('OPENAI_BASE_URL', f'https://{host}/v1')

    _is_an_error(outage, asked)

    assert asked == ['ultra']


@pytest.mark.parametrize('code', BLOCK_CODES)
def test_a_request_that_the_safety_system_blocked_is_not_sent_again(
    code: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocked = refusal('Flagged.', code=code)
    asked = _server(monkeypatch, BLOCK_CODES[code], blocked)

    _is_an_error(blocked, asked)

    assert asked == ['ultra']
