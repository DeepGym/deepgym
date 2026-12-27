"""A request OpenAI's safety system blocked, when the block comes as an error, not as a failed
response: a refused request (HTTP 400 or 403), or an error event inside a stream.

The real SDK over mock transports, no provider called. The rule is
:func:`deepgym.agents.base.safety_block`; blocked responses are in the agents' own tests.
"""

from __future__ import annotations

import json
from contextlib import closing

import pytest

from deepgym.agents import OpenAIComputerAgent, OpenAIToolAgent
from deepgym.agents.base import TASK_TRIGGERS_SAFETY, Budget, BudgetTracker
from deepgym.agents.completion import openai_reply, unanswered_result
from deepgym.agents.providers import openai_failed
from deepgym.models import Action
from tests.agents.test_api import GET_BUG, _install, function_call, response
from tests.agents.test_computer import CLICK, _Startable
from tests.agents.test_openai_reasoning_summary import _run
from tests.http_app import App, app_session
from tests.sdk_stubs import BLOCK_CODES, _sse, install, openai_sse

THOUGHT = {'type': 'reasoning', 'id': 'rs-1', 'summary': []}
REFUSED = {
    400: 'OpenAI BadRequestError 400: Flagged.',
    403: 'OpenAI PermissionDeniedError 403: Flagged.',
}


def _error(code: str) -> dict:
    return {'message': 'Flagged.', 'type': 'invalid_request_error', 'param': None, 'code': code}


def _refuse(monkeypatch: pytest.MonkeyPatch, status: int, code: str, call: dict | None) -> None:
    """Refuse each request with *status* and *code*, after a first reply with *call* if given."""

    def respond(httpx, index):
        if call and index == 0:
            return httpx.Response(200, json=response(call))
        return httpx.Response(status, json={'error': _error(code)})

    _install(monkeypatch, 'openai', respond)


@pytest.mark.parametrize('code', BLOCK_CODES)
@pytest.mark.parametrize('answered', [False, True], ids=['first-request', 'after-a-reply'])
@pytest.mark.parametrize(
    'kind,call',
    [('computer', CLICK), ('tool', function_call('tracker', GET_BUG))],
    ids=['computer', 'tool'],
)
def test_a_refused_request_is_judged_only_after_the_models_first_reply(
    kind: str, call: dict, answered: bool, code: str, app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    _refuse(monkeypatch, BLOCK_CODES[code], code, call if answered else None)
    result, _ = _run(kind, app, summary=False)

    refused = REFUSED[BLOCK_CODES[code]]
    if answered:  # the conversation set it off: the state reached is judged, like a refusal
        assert (result.termination_reason, result.error) == ('safety_check', refused)
    else:  # the task itself did: no verdict, and the error says so to the gym's owner
        refused = f'{TASK_TRIGGERS_SAFETY}: {refused}'
        assert (result.termination_reason, result.error) == ('provider_error', refused)


@pytest.mark.parametrize(
    'code,ending',
    [
        ('misalignment_policy_violation', 'safety_check'),
        ('unsupported_country_region_territory', 'provider_error'),
    ],
    ids=['a block', 'the account'],
)
def test_the_code_of_a_403_decides_not_the_status(
    code: str, ending: str, app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 403 is the account's and has no verdict, unless its code names a safety block."""
    _refuse(monkeypatch, 403, code, CLICK)
    result, abandoned = _run('computer', app, summary=False)

    assert (result.termination_reason, result.error) == (ending, REFUSED[403])
    assert bool(abandoned) is (ending == 'provider_error')  # no verdict


@pytest.mark.parametrize('form', ['refused', 'failed'])
@pytest.mark.parametrize('kind', ['computer', 'tool'])
def test_a_step_before_the_run_counts_as_the_models_own(
    kind: str, form: str, app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first request then holds what that step left, so the state reached is judged."""
    blocked: tuple[int, dict] = (400, {'error': _error('bio_policy')})
    if form == 'failed':
        blocked = 200, response(status='failed', error=_error('bio_policy'))
    _install(monkeypatch, 'openai', lambda httpx, _: httpx.Response(blocked[0], json=blocked[1]))
    if kind == 'computer':
        agent, session, step = OpenAIComputerAgent('test'), _Startable(), Action(action_type='wait')
    else:
        step = Action(action_type='tool', tool='tracker', arguments=GET_BUG)
        agent, session = OpenAIToolAgent('test'), app_session(app.url)

    with closing(session):
        session.start()
        seen = session.step(step).observation
        result = agent.run(session, seen, task='Go on', budget=Budget())

    assert result.termination_reason == 'safety_check'


@pytest.mark.parametrize('code', BLOCK_CODES)
def test_a_refused_single_turn_request_names_the_task(
    code: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = json.dumps({'error': _error(code)}).encode()
    install(monkeypatch, 'openai', BLOCK_CODES[code], body)

    reply = openai_reply('gpt-test', 'Write solve().')

    refused = f'{TASK_TRIGGERS_SAFETY}: {REFUSED[BLOCK_CODES[code]]}'
    assert (reply.termination, reply.error) == ('provider_error', refused)


@pytest.mark.parametrize('code', BLOCK_CODES)
@pytest.mark.parametrize(
    'text,items,answered',
    [('', [], False), ('', [THOUGHT], True), ('def solve(', [], True)],
    ids=['at-the-start', 'after-a-thought', 'after-text'],
)
@pytest.mark.parametrize('event', ['error', 'response.failed'])
def test_a_blocked_stream_is_judged_only_once_the_models_output_had_begun(
    event: str,
    text: str,
    items: list[dict],
    answered: bool,
    code: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed response may list no output, so what was streamed before it counts."""
    came = [{'type': 'response.output_item.added', 'output_index': 0, 'item': i} for i in items]
    blocked: dict = {'type': event, 'error': _error(code)}
    said = 'Response stream failed: APIError: Flagged.'
    if event == 'response.failed':
        failed = response(status='failed', error={'code': code, 'message': 'Flagged.'})
        blocked = {'type': event, 'response': failed}
        said = f'Response did not complete: failed ({code}: Flagged.)'
    body = openai_sse(text, finished=False) + _sse([*came, blocked])
    install(monkeypatch, 'openai', 200, body)

    reply = openai_reply('gpt-test', 'Write solve().')

    assert reply.termination == ('safety_check' if answered else 'provider_error')
    assert reply.error == (said if answered else f'{TASK_TRIGGERS_SAFETY}: {said}')
    assert unanswered_result(reply).has_verdict is answered


class _BlockedError(Exception):
    """The SDK's error for a blocked request, as :func:`openai_failed` reads it."""

    code, status_code = 'cyber_policy', 400


def test_a_blocked_request_after_the_time_ran_out_ends_as_the_time_budget() -> None:
    tracker = BudgetTracker(Budget(max_seconds=1e-100))
    ending = openai_failed(_BlockedError(), tracker, summary=False, answered=False)
    assert ending == ('time_budget', 'OpenAI _BlockedError 400')
