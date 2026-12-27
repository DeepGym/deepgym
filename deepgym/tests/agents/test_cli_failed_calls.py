"""A CLI agent's model call that failed: whose failure it is, from what the CLI printed.

The rule is in :mod:`deepgym.agents.cli_failures`. Replays of whole recordings are in
``test_cli_failed_call_recordings.py``.
"""

from __future__ import annotations

import json

import pytest
from pydantic import JsonValue

from deepgym.agents.base import TASK_TRIGGERS_SAFETY, provider_failed
from deepgym.agents.cli_failures import failed_call
from tests.agents.test_cli import parser, stream


@pytest.mark.parametrize(
    'message,before,reason',
    [
        ('unexpected status 401 Unauthorized: Incorrect API key provided', None, 'provider_error'),
        ('unexpected status 503 Service Unavailable: Unknown error', 'reasoning', 'provider_error'),
        (
            'exceeded retry limit, last status: 429 Too Many Requests, request id: req_1',
            'command_execution',
            'provider_error',
        ),
        ('unexpected status 404 Not Found: Not Found', None, 'setup_error'),
        ('unexpected status 408 Request Timeout: Timed out', None, 'setup_error'),
        ('unexpected status 422 Unprocessable Entity: Unknown parameter', 'error', 'setup_error'),
        ('unexpected status 413 Payload Too Large: Input too long', 'agent_message', 'error'),
        ('The tool printed: unexpected status 503 Service Unavailable', 'reasoning', 'error'),
        ('unexpected status 5030 Odd', 'reasoning', 'error'),
    ],
)
def test_codex_failed_call_is_classified_by_the_status_it_prints(
    message: str, before: str | None, reason: str
) -> None:
    """`codex exec --json` gives a failed turn a message only: no structured code arrives."""
    events = parser('openai')
    if before:  # an error item is the CLI's own notice, not the model's output
        item = {'id': 'item_0', 'type': before, 'text': 'working', 'message': 'Falling back'}
        assert events.consume({'type': 'item.completed', 'item': item}) is None
    assert events.consume({'type': 'turn.failed', 'error': {'message': message}}) == reason
    assert events.finish(1, None, first_action=True) == reason


@pytest.mark.parametrize(
    'status,answered,reason',
    [
        (401, False, 'provider_error'),
        (403, True, 'provider_error'),
        (429, True, 'provider_error'),
        (529, True, 'provider_error'),
        (400, False, 'setup_error'),
        (404, False, 'setup_error'),
        (400, True, 'error'),
        (None, True, 'error'),
        ('429', True, 'error'),
        (True, True, 'error'),
    ],
)
def test_claude_failed_call_is_classified_by_its_http_status(
    status: object, answered: bool, reason: str
) -> None:
    events = parser('anthropic')
    if answered:
        assert events.consume(stream('claude')[1]) is None
    failed = {'type': 'result', 'subtype': 'success', 'is_error': True, 'result': 'API Error'}
    assert events.consume({**failed, 'api_error_status': status}) == reason
    assert events.finish(1, None, first_action=True) == reason


# What Codex 0.173.0 printed as the message of the failed turn when a stand-in for the
# provider refused a model call for the account's credit or a spend limit.
CODEX_ACCOUNT_REFUSALS = [
    'Quota exceeded. Check your plan and billing details.',  # HTTP 429 insufficient_quota
    'Your API project has reached its spend limit.',  # HTTP 429 project_spend_limit_exceeded
    # Not run: the release's source words a key's and an organization's limit the same way.
    'Your API key has reached its spend limit.',
    'Your API organization has reached its spend limit.',
    # An HTTP 400 comes out as the body the provider sent.
    '{"error": {"message": "Billing hard limit has been reached", "type": '
    '"invalid_request_error", "param": null, "code": "billing_hard_limit_reached"}}',
    'unexpected status 402 Payment Required: Payment required., url: '
    'http://127.0.0.1:61903/v1/responses, request id: req_fake_refusal',
]
# And when the stand-in failed as a provider itself does, with a status this release words
# in a sentence of its own: no number is left to read.
CODEX_UNNUMBERED_STATUSES = [
    'We\u2019re currently experiencing high demand, which may cause temporary errors.',  # 500
    'Selected model is at capacity. Please try a different model.',  # 503 server_is_overloaded
    'rate limit exceeded: Slow down: reduce your request rate.',  # 503 slow_down
]
# An HTTP 400 that is no refusal of the account, as Codex 0.173.0 printed it: the body the
# stand-in sent, and nothing else.
CODEX_PLAIN_400 = (
    '{"error": {"message": "Invalid value: \'bogus\'. Supported values are: \'low\', '
    '\'medium\' and \'high\'.", "type": "invalid_request_error", "param": '
    '"reasoning.effort", "code": "invalid_value"}}'
)
# A request the provider's safety system blocked, as Codex 0.180.0 printed it for an HTTP 400
# and inside a stream: the stand-in's words, or Codex's own when it sent none.
CODEX_SAFETY_BLOCKS = [
    'This content was flagged for possible cybersecurity risk. If this seems wrong, try '
    'rephrasing your request.',
    'This request has been flagged for possible cybersecurity risk.',
    'This content was flagged for possible biological risk.',
    # Codex's own screen takes these words for a biological block too.
    'This request has been flagged for possible biological risk.',
    'This request was blocked due to a misalignment policy violation.',
]


@pytest.mark.parametrize('answered', [False, True])
@pytest.mark.parametrize('message', [*CODEX_ACCOUNT_REFUSALS, *CODEX_UNNUMBERED_STATUSES])
def test_codex_failure_the_provider_owns_is_a_provider_error_before_and_after_the_first_output(
    message: str, answered: bool
) -> None:
    events = parser('openai')
    if answered:
        assert events.consume(stream('codex')[3]) is None
    failed = {'type': 'turn.failed', 'error': {'message': message}}
    assert events.consume(failed) == 'provider_error'
    assert events.finish(1, None) == 'provider_error'


@pytest.mark.parametrize(
    'named',
    [
        {'type': 'insufficient_quota', 'code': None},
        {'code': 'insufficient_quota'},
        {'code': 'credit_balance_exhausted'},
        {'code': 'billing_hard_limit_reached'},
        {'code': 'organization_usage_limit_exceeded'},
        {'code': 'organization_spend_limit_exceeded'},
        {'code': 'project_spend_limit_exceeded'},
        {'code': 'api_key_spend_limit_exceeded'},
    ],
)
def test_codex_400_whose_body_names_an_account_refusal_is_a_provider_error(
    named: dict[str, str | None],
) -> None:
    """Codex prints the body of an HTTP 400: its type or code is the provider's own name."""
    error = {'message': 'Refused.', 'type': 'invalid_request_error', 'param': None, **named}
    events = parser('openai')
    assert events.consume(stream('codex')[3]) is None
    failed = {'type': 'turn.failed', 'error': {'message': json.dumps({'error': error})}}
    assert events.consume(failed) == 'provider_error'
    assert events.finish(1, None) == 'provider_error'


@pytest.mark.parametrize(
    'message',
    [
        CODEX_PLAIN_400,
        # The word in what the provider said, not in the type or code it gave.
        '{"error": {"message": "insufficient_quota", "type": "invalid_request_error"}}',
        '{"error": "insufficient_quota"}',
        '["insufficient_quota"]',
        pytest.param('[' * 100_000, id='nested too deep to read'),
        # A sentence of the CLI's own, but not at the start of what it said.
        'The tool printed: Quota exceeded. Check your plan and billing details.',
        'The tool printed: Selected model is at capacity. Please try a different model.',
        'The tool printed: This content was flagged for possible cybersecurity risk.',
        # A model the provider does not know (HTTP 404, code model_not_found), as Codex
        # 0.173.0 printed it: the stand-in's message, with no status and no code.
        'The model `gpt-6-astra` does not exist or you do not have access to it.',
        'stream disconnected before completion: Incomplete response returned, reason: '
        'content_filter',
        # Codex's words for any stream that broke off, which the agent can bring about.
        'stream disconnected before completion: stream closed before response.completed',
    ],
)
def test_codex_failure_after_the_first_output_that_names_no_provider_failure_is_scored(
    message: str,
) -> None:
    events = parser('openai')
    assert events.consume(stream('codex')[3]) is None
    assert events.consume({'type': 'turn.failed', 'error': {'message': message}}) == 'error'
    assert events.finish(1, None) == 'error'


def test_codex_400_before_the_first_output_is_a_setup_error() -> None:
    """Codex prints an HTTP 400 as the provider's error body with no status: before the
    model's first output it is a request the provider turned down as it was set up."""
    events = parser('openai')
    failed = {'type': 'turn.failed', 'error': {'message': CODEX_PLAIN_400}}
    assert events.consume(failed) == 'setup_error'
    assert events.finish(1, None, first_action=True) == 'setup_error'


@pytest.mark.parametrize('message', CODEX_SAFETY_BLOCKS)
@pytest.mark.parametrize(
    'answered,first_action,reason',
    [(False, True, 'provider_error'), (False, False, 'error'), (True, False, 'safety_check')],
)
def test_codex_call_the_safety_system_blocked_turns_on_the_first_output(
    answered: bool, first_action: bool, reason: str, message: str
) -> None:
    """Before the model's first output the task set the block off: no verdict on the agent's first
    action, and the error says so for the gym's owner. After it the conversation did: scored."""
    events = parser('openai')
    if answered:
        assert events.consume(stream('codex')[3]) is None
    assert events.consume({'type': 'turn.failed', 'error': {'message': message}}) is not None
    assert events.finish(1, None, first_action=first_action) == reason
    assert events.error == (message if answered else f'{TASK_TRIGGERS_SAFETY}: {message}')


class _StatusError(Exception):
    """A provider SDK's error for an HTTP status, as the API agents see one."""

    __module__ = 'openai'

    def __init__(self, status_code: int) -> None:
        super().__init__(f'HTTP {status_code}')
        self.status_code = status_code


def test_cli_and_api_agents_differ_only_on_a_408_and_a_409() -> None:
    """An API agent's request leaves from the host, and its SDK sends one that met either again.
    A CLI's leaves from the sandbox, where the agent runs."""

    def cli_says_provider(status: int) -> bool:
        reason, _ = failed_call('failed', status, answered=True, out_of_credit=False)
        return reason == 'provider_error'

    differ = [
        status
        for status in range(400, 600)
        if cli_says_provider(status) != provider_failed(_StatusError(status))
    ]
    assert differ == [408, 409]
    assert cli_says_provider(402) and not cli_says_provider(408)


def api_error(text: str, status: int | None, category: str | None) -> list[dict[str, JsonValue]]:
    """The two events Claude Code 2.1.334 ends a run with when a model call failed: the
    message it writes itself, with its category of the failure, then the result."""
    message = {
        'id': 'api-error',
        'model': '<synthetic>',
        'content': [{'type': 'text', 'text': text}],
        'usage': {'input_tokens': 0, 'output_tokens': 0},
    }
    return [
        {'type': 'assistant', 'message': message, 'error': category, 'api_error_status': status},
        {
            'type': 'result',
            'subtype': 'success',
            'is_error': True,
            'api_error_status': status,
            'result': text,
        },
    ]


# The provider's words for a spend limit the account's owner set, as Claude Code 2.1.334
# printed them. The date is the stand-in's.
SPEND_LIMIT = (
    'API Error: 400 You have reached your specified {}API usage limits. You will regain '
    'access on 2027-01-01 at 00:00 UTC.'
)
# Another HTTP 400, as Claude Code 2.1.334 printed the stand-in's message.
PLAIN_400 = 'API Error: 400 messages.1.content.0.text: text content blocks must be non-empty'


@pytest.mark.parametrize('answered', [False, True])
@pytest.mark.parametrize(
    'text,status,category',
    [
        ('Credit balance is too low', 400, 'billing_error'),
        (SPEND_LIMIT.format(''), 400, 'unknown'),
        (SPEND_LIMIT.format('workspace '), 400, 'unknown'),
        ('API Error: 402 There is an issue with your billing information.', 402, 'unknown'),
    ],
)
def test_claude_account_refusal_is_a_provider_error_before_and_after_the_first_output(
    text: str, status: int, category: str, answered: bool
) -> None:
    events = parser('anthropic')
    if answered:
        assert events.consume(stream('claude')[1]) is None
    said, failed = api_error(text, status, category)
    assert events.consume(said) is None
    assert events.consume(failed) == 'provider_error'
    assert events.finish(1, None) == 'provider_error'


@pytest.mark.parametrize('answered,reason', [(False, 'setup_error'), (True, 'error')])
@pytest.mark.parametrize(
    'text,category',
    [
        (PLAIN_400, 'unknown'),
        # Not run: a message and category the release's own code holds.
        ('API Error: 400 due to tool use concurrency issues.', 'invalid_request'),
        # The provider's words for a spend limit, but not at the start of what it said.
        ('API Error: 400 tool_result: You have reached your specified API usage limits', 'unknown'),
        # Its own words for an answer that is none, quoted by the provider.
        (
            'API Error: 400 API Error: API returned an empty or malformed response (HTTP 200)',
            'unknown',
        ),
    ],
)
def test_claude_400_that_names_no_account_refusal_keeps_its_reason(
    text: str, category: str, answered: bool, reason: str
) -> None:
    events = parser('anthropic')
    if answered:
        assert events.consume(stream('claude')[1]) is None
    said, failed = api_error(text, 400, category)
    assert events.consume(said) is None
    assert events.consume(failed) == reason
    assert events.finish(1, None, first_action=True) == reason
