"""Model calls that failed through the provider, a gateway or the account: no verdict, whenever
they come. A request that the policy's own conversation can have spoiled stays scored.

The real SDKs over mock transports, no provider called, and what the CLIs print. Their other
failures are in ``test_cli_failed_calls.py``, answers that are none of the API's in
``test_no_response.py``.
"""

from __future__ import annotations

import pytest

from deepgym.agents import (
    AnthropicComputerAgent,
    AnthropicToolAgent,
    OpenAIComputerAgent,
    OpenAIToolAgent,
)
from deepgym.agents.base import AgentResult, Budget, provider_failed
from deepgym.agents.completion import openai_reply, unanswered_result
from tests.agents.test_api import _install, response, use
from tests.agents.test_api import stream as anthropic_stream
from tests.agents.test_cli import parser
from tests.agents.test_cli import stream as recorded
from tests.agents.test_computer import CLICK, FakeSession
from tests.http_app import App, app_session
from tests.sdk_stubs import _sse, install, openai_sse

SPEND_LIMIT = (
    'You have reached your specified API usage limits. You will regain access on 2027-01-01 at '
    '00:00 UTC.'
)
NO_CREDIT = (
    'Your credit balance is too low to access the Anthropic API. Please go to Plans & Billing to '
    'upgrade or purchase credits.'
)


class _ApiError(Exception):
    """An SDK's error for one that came inside a stream: its body, and no status that tells."""

    def __init__(self, body: object) -> None:
        super().__init__('Failed.')
        self.body = body


@pytest.mark.parametrize(
    'error',
    [
        # OpenAI's guides on rate limits and errors: overload, a rate limit, the account.
        {'type': 'server_error'},
        {'type': 'service_unavailable_error'},
        {'code': 'server_is_overloaded'},
        {'code': 'slow_down'},
        {'type': 'tokens'},
        {'type': 'requests'},
        {'code': 'rate_limit_exceeded'},
        {'type': 'insufficient_quota'},
        {'code': 'credit_balance_exhausted'},
        {'code': 'billing_hard_limit_reached'},
        {'code': 'organization_usage_limit_exceeded'},
        {'code': 'organization_spend_limit_exceeded'},
        {'code': 'project_spend_limit_exceeded'},
        {'code': 'api_key_spend_limit_exceeded'},
        # Anthropic's guide on errors: what it names an HTTP 401, 402, 403, 429, 500, 504 and 529.
        {'type': 'authentication_error'},
        {'type': 'billing_error'},
        {'type': 'permission_error'},
        {'type': 'rate_limit_error'},
        {'type': 'api_error'},
        {'type': 'timeout_error'},
        {'type': 'overloaded_error'},
        {'type': 'invalid_request_error', 'message': SPEND_LIMIT},
        {'type': 'invalid_request_error', 'message': SPEND_LIMIT.replace('API', 'workspace API')},
        {'type': 'invalid_request_error', 'message': NO_CREDIT},
    ],
    ids=lambda error: error.get('message', next(iter(error.values())))[:40],
)
def test_an_error_that_names_the_provider_or_the_account_is_not_the_policys(error: dict) -> None:
    assert provider_failed(_ApiError(error))
    assert provider_failed(_ApiError({'type': 'error', 'error': error}))  # Anthropic nests it


@pytest.mark.parametrize(
    'error',
    [
        {'type': 'invalid_request_error', 'code': 'context_length_exceeded'},
        {'type': 'invalid_request_error', 'code': 'invalid_prompt'},
        {'type': 'invalid_request_error', 'code': ['server_error']},
        {'type': 'request_too_large'},
        {'type': 'invalid_request_error', 'message': f'messages.1: {SPEND_LIMIT}'},
        {'message': None},
        'server_error',
    ],
)
def test_an_error_that_names_neither_can_be_the_policys(error: object) -> None:
    assert not provider_failed(_ApiError(error))


def test_an_overloaded_model_inside_a_stream_is_no_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    error = {
        'type': 'service_unavailable_error',
        'code': 'server_is_overloaded',
        'message': 'Our servers are currently overloaded. Please try again later.',
        'param': None,
    }
    body = openai_sse('def solve(', finished=False) + _sse([{'type': 'error', 'error': error}])
    install(monkeypatch, 'openai', 200, body)

    reply = openai_reply('gpt-test', 'Write solve().')

    assert reply.termination == 'provider_error'
    assert not unanswered_result(reply).has_verdict


def _run(kind: str, app: App) -> tuple[AgentResult, bool]:
    """Run the agent of *kind*; return its result and whether its session got a verdict."""
    tool_agents = {'openai tool': OpenAIToolAgent, 'anthropic tool': AnthropicToolAgent}
    if tool_agent := tool_agents.get(kind):
        with app_session(app.url) as session:
            agent = tool_agent('test')
            result = agent.run(session, session.start(), task='Triage', budget=Budget())
            return result, session.score().error_type not in ('provider_error', 'setup_error')
    computer = FakeSession()
    agent = {'openai': OpenAIComputerAgent, 'anthropic': AnthropicComputerAgent}[kind]('test')
    result = agent.run(computer, computer.observation, task='Save it', budget=Budget())
    return result, not computer.abandoned


@pytest.mark.parametrize(
    'status,error,ending',
    [
        (408, {'type': 'invalid_request_error', 'message': 'Timed out.'}, 'provider_error'),
        (409, {'type': 'invalid_request_error', 'message': 'Conflict.'}, 'provider_error'),
        (400, {'type': 'invalid_request_error', 'message': SPEND_LIMIT}, 'provider_error'),
        (400, {'type': 'invalid_request_error', 'message': NO_CREDIT}, 'provider_error'),
        (400, {'type': 'invalid_request_error', 'message': 'messages.1: too long'}, 'error'),
        (413, {'type': 'request_too_large', 'message': 'Too large.'}, 'error'),
        (422, {'type': 'invalid_request_error', 'message': 'Unprocessable.'}, 'error'),
    ],
)
@pytest.mark.parametrize('kind', ['openai', 'anthropic'])
def test_a_refused_request_is_the_policys_only_if_its_conversation_can_be_why(
    kind: str, status: int, error: dict, ending: str, app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    def respond(httpx, index):
        if index:
            return httpx.Response(status, json={'error': error})
        if kind == 'openai':
            return httpx.Response(200, json=response(CLICK))
        click = use('computer', {'action': 'left_click', 'coordinate': [1, 2]})
        return httpx.Response(200, content=anthropic_stream(click))

    _install(monkeypatch, kind, respond)
    result, judged = _run(kind, app)

    assert (result.termination_reason, judged) == (ending, ending == 'error')


# As Codex 0.180.0 and Claude Code 2.1.352 printed them, answered by a stand-in.
CLI_SENTENCES = {
    'HTTP 503, policy_capacity_unavailable': (
        'openai',
        'Policy-restricted capacity is unavailable. Please try again later.',
    ),
    'HTTP 429, flex_unavailable': ('openai', 'Flex capacity unavailable.'),
    'HTTP 403, a page of Cloudflare': (
        'openai',
        'Access blocked by Cloudflare. This usually happens when connecting from a restricted '
        'region (status 403 Forbidden), url: http://127.0.0.1:61903/v1/responses',
    ),
    'a failed response, server_error': (  # with OpenAI's words for one
        'openai',
        'stream disconnected before completion: An error occurred while processing your request. '
        'You can retry your request, or contact us through our help center at help.openai.com if '
        'the error persists. Please include the request ID req_fake in your message.',
    ),
    'HTTP 200, a page': (
        'anthropic',
        'API Error: API returned an empty or malformed response (HTTP 200) — check for a proxy or '
        'gateway intercepting the request. Response: content-type html',
    ),
}


@pytest.mark.parametrize('answered', [False, True], ids=['first-request', 'after-a-reply'])
@pytest.mark.parametrize('provider,said', CLI_SENTENCES.values(), ids=CLI_SENTENCES)
def test_a_cli_that_names_the_failure_only_in_words_is_understood(
    provider: str, said: str, answered: bool
) -> None:
    events = parser(provider)
    failed = {'type': 'turn.failed', 'error': {'message': said}}
    if provider == 'anthropic':
        failed = {'type': 'result', 'subtype': 'success', 'is_error': True, 'result': said}
    if answered:
        reply = recorded('codex')[3] if provider == 'openai' else recorded('claude')[1]
        assert events.consume(reply) is None
    assert events.consume(failed) == 'provider_error'
    assert (events.finish(1, None), events.error) == ('provider_error', said)


def test_a_status_of_no_model_call_does_not_count_as_one() -> None:
    """A sandbox provider answers 408 to a command that ran past its time, the policy's."""
    timed_out = RuntimeError('Timed out')
    timed_out.status_code = 408  # type: ignore[attr-defined]
    assert not provider_failed(timed_out)
