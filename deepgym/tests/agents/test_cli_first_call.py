"""A CLI's model call that fails before the model has said or done anything: no verdict
(``setup_error``), as for the API agents (``test_first_call.py``). A first reply that ends badly
by itself is scored, though a CLI may show nothing of it.

The words are what the real CLIs printed of a stand-in's answers.
"""

from __future__ import annotations

import pytest

from tests.agents.test_cli import parser, stream
from tests.agents.test_cli_failed_calls import api_error

HELD_BACK = 'Output blocked by content filtering policy'


def _failed(
    provider: str, said: str, category: str | None, status: int | None = None
) -> list[dict]:
    """What a CLI ends with after a failed call. Only Claude Code names its *category* and
    *status*."""
    if provider == 'openai':
        return [{'type': 'turn.failed', 'error': {'message': said}}]
    return api_error(said, status, category)


# What Codex 0.180.0 and Claude Code 2.1.352 printed, with no status.
CLI_FAILURES = {
    'an-unknown-model': ('openai', 'The model `x` does not exist or you do not have access to it.'),
    'a-stream-that-broke-off': (
        'openai',
        'stream disconnected before completion: stream closed before response.completed',
    ),
    'a-lost-connection': (
        'anthropic',
        'API Error: Connection dropped (ECONNRESET). Check the gateway set in ANTHROPIC_BASE_URL, '
        'then try again.',
    ),
}


@pytest.mark.parametrize(
    'answered,first_action,reason',
    [(False, True, 'setup_error'), (True, True, 'error'), (False, False, 'error')],
    ids=['first-call', 'after-an-output', 'of-a-later-action'],
)
@pytest.mark.parametrize('provider,said', CLI_FAILURES.values(), ids=CLI_FAILURES)
def test_a_clis_failed_call_is_scored_only_after_an_output(
    provider: str, said: str, answered: bool, first_action: bool, reason: str
) -> None:
    events = parser(provider)
    output = stream('codex')[3] if provider == 'openai' else stream('claude')[1]
    if answered:
        assert events.consume(output) is None
    for event in _failed(provider, said, 'server_error'):
        events.consume(event)

    assert (events.finish(1, None, first_action=first_action), events.error) == (reason, said)


@pytest.mark.parametrize(
    'category',
    [
        'account_on_hold',
        'authentication_failed',
        'cloud_credential_error',
        'invalid_request',
        'model_not_found',
        'oauth_org_not_allowed',
        'overloaded',
        'rate_limit',
        'server_error',
    ],
)
def test_claude_request_that_failed_without_a_status_is_no_verdict(category: str) -> None:
    """All that Claude Code calls a failed request, but for `billing_error`: the account's."""
    events = parser('anthropic')
    for event in _failed('anthropic', 'Not logged in', category):
        events.consume(event)

    assert events.finish(1, None, first_action=True) == 'setup_error'


@pytest.mark.parametrize(
    'provider,said,category,status',
    [
        ('openai', 'Incomplete response returned, reason: max_output_tokens', None, None),
        (
            'openai',
            'stream disconnected before completion: Incomplete response returned, reason: '
            'content_filter',
            None,
            None,
        ),
        (
            'anthropic',
            "API Error: Claude's response exceeded the 128000 output token maximum. To configure "
            'this behavior, set the CLAUDE_CODE_MAX_OUTPUT_TOKENS environment variable.',
            'max_output_tokens',
            None,
        ),
        (
            'anthropic',
            'API Error: The model has reached its context window limit.',
            'max_output_tokens',
            None,
        ),
        (
            'anthropic',
            "The model's tool call could not be parsed (retry also failed).",
            None,
            None,
        ),
        ('anthropic', f'API Error: {HELD_BACK}', 'unknown', None),
        ('anthropic', f'API Error: 400 {HELD_BACK}', 'unknown', 400),
        # Any end that it does not call a failed request.
        ('anthropic', 'API Error: Something new.', 'unknown', None),
    ],
)
def test_the_end_of_a_first_reply_is_the_policys_though_the_cli_shows_none_of_it(
    provider: str, said: str, category: str | None, status: int | None
) -> None:
    """All of it was thinking, say: the model used up what it may write."""
    events = parser(provider)
    for event in _failed(provider, said, category, status):
        events.consume(event)

    assert events.finish(1, None, first_action=True) == 'error'


def test_a_reply_that_was_cut_after_a_failed_request_is_an_output() -> None:
    events = parser('anthropic')
    lost, _ = _failed('anthropic', CLI_FAILURES['a-lost-connection'][1], 'server_error')
    cut = 'API Error: The model has reached its context window limit.'
    for event in [lost, *_failed('anthropic', cut, 'max_output_tokens')]:
        events.consume(event)

    assert events.finish(1, None, first_action=True) == 'error'


@pytest.mark.parametrize(
    'marks,reason',
    [
        ({'isSynthetic': True}, 'error'),
        ({'isSynthetic': True, 'refusal_retry': True}, 'setup_error'),
        ({}, 'setup_error'),
    ],
    ids=['asked-again', 'after-a-refusal', 'another-message'],
)
def test_a_reply_that_claude_code_asks_for_again_is_an_output(
    marks: dict[str, bool], reason: str
) -> None:
    """It prints nothing else of a tool call that it could not parse. What it says when it asks
    again after a refusal is no sign of one: the task can have set the refusal off."""
    asked = {
        'type': 'user',
        'message': {
            'role': 'user',
            'content': [
                {
                    'type': 'text',
                    'text': 'The previous response failed to produce a valid tool call. Please '
                    'retry the tool call now.',
                }
            ],
        },
        'parent_tool_use_id': None,
    }
    events = parser('anthropic')
    assert events.consume({**asked, **marks}) is None
    for event in _failed('anthropic', 'API Error: 400 Bad.', 'invalid_request', 400):
        events.consume(event)

    assert events.finish(1, None, first_action=True) == reason


@pytest.mark.parametrize('provider', ['openai', 'anthropic'])
def test_a_cli_that_died_without_a_word_is_still_scored(provider: str) -> None:
    """The CLI says nothing of a failed call, so a first command may have ended it."""
    assert parser(provider).finish(-9, None, first_action=True) == 'error'
