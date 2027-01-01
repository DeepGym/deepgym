"""What a screen attempt cost: the cost its trace records, its token counts at the list prices.

The real SDKs answer over in-memory transports: no provider is called and no key is read.
"""

from pathlib import Path

import pytest

from deepgym import DeepGym, load_environment, screen_runner
from deepgym.agents import AgentResult
from deepgym.agents.providers import OpenAIMaximum
from deepgym.console.job_agents import session_agent
from deepgym.exceptions import SandboxError
from deepgym.models import Action, MultiTurnEnvironment
from deepgym.screen import ScreenAttempt
from deepgym.traces import load_trace
from deepgym.traces.capture import traces_dir
from tests.agents.test_api import PRICES, REPLY_COST, _install, anthropic, stream, text, use
from tests.http_app import app_env
from tests.sdk_stubs import install, openai_sse

PASSES = 'print(\'{"score":1.0,"passed":true}\')'


@pytest.fixture(autouse=True)
def traces_in_a_temporary_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path))


def traced_cost(attempt: ScreenAttempt) -> float | None:
    """What the attempt's saved trace says it cost: the report must say the same."""
    return load_trace(traces_dir() / f'{attempt.trace_id}.jsonl').cost_usd


def one_reply(monkeypatch: pytest.MonkeyPatch, status: int, **settings: object) -> ScreenAttempt:
    """Screen coin_change once with a reply of 10 input and 5 output tokens, or an error."""
    env = load_environment('coin_change')
    body = openai_sse(env.reference_solution) if status == 200 else b'{"error": {"message": "x"}}'
    install(monkeypatch, 'openai', status, body)
    runner = screen_runner.make_runner(DeepGym(mode='local'), 'openai-completion', **settings)
    return runner(env, 'test', 1)


def one_session(monkeypatch: pytest.MonkeyPatch) -> ScreenAttempt:
    """Screen a session once with the Anthropic tool agent, whose replies are already stubbed."""
    monkeypatch.setattr(
        screen_runner, 'anthropic_limits', lambda _: ('test', ['max'], 333333, None)
    )
    runner = screen_runner.make_runner(DeepGym(mode='local'), 'anthropic-tool', prices=PRICES)
    return runner(app_env('http://127.0.0.1:1', final_verifier_code=PASSES), 'test', 1)


def test_a_reply_costs_its_token_counts_at_the_list_prices(monkeypatch: pytest.MonkeyPatch) -> None:
    attempt = one_reply(monkeypatch, 200, prices=PRICES)

    assert attempt.score == 1
    assert attempt.cost_usd == traced_cost(attempt) == pytest.approx((10 * 3 + 5 * 15) / 1_000_000)


def test_an_attempt_without_list_prices_has_no_known_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    assert one_reply(monkeypatch, 200).cost_usd is None


def test_a_reply_the_provider_failed_has_no_known_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    attempt = one_reply(monkeypatch, 500, prices=PRICES)

    assert attempt.reason == 'provider_error'
    assert attempt.cost_usd is None  # the request may have been billed: unknown, not 0


def test_an_effort_level_the_model_refuses_leaves_the_cost_known(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = load_environment('coin_change')
    refused = {'message': 'x', 'code': 'unsupported_value', 'param': 'reasoning.effort'}

    def respond(httpx, index):
        if index == 0:  # the first effort level tried is one this model does not take
            return httpx.Response(400, json={'error': refused})
        reply = openai_sse(env.reference_solution)
        return httpx.Response(200, headers={'content-type': 'text/event-stream'}, content=reply)

    sent = _install(monkeypatch, 'openai', respond)
    runner = screen_runner.make_runner(DeepGym(mode='local'), 'openai-completion', prices=PRICES)

    attempt = runner(env, 'test', 1)

    assert len(sent) == 2 and attempt.score == 1
    reply_alone = pytest.approx((10 * 3 + 5 * 15) / 1_000_000)
    assert attempt.cost_usd == traced_cost(attempt) == reply_alone


@pytest.mark.parametrize(
    'kind',
    [
        'anthropic-tool',
        'openai-tool',
        'anthropic-computer',
        'openai-computer',
        'claude-code',
        'codex',
    ],
)
def test_every_session_harness_costs_its_replies_at_the_screen_prices(kind: str) -> None:
    harness = session_agent(
        kind,
        'test',
        allow_model_credentials=False,
        prices=PRICES,
        openai_effort=OpenAIMaximum(),
        anthropic={},
    )

    assert harness.prices == PRICES


@pytest.mark.parametrize('cost', [-0.01, float('inf'), float('nan')])
def test_an_attempt_refuses_a_cost_that_is_not_an_amount(cost: float) -> None:
    with pytest.raises(ValueError, match='cost_usd'):
        ScreenAttempt(trace_id='t', score=0.0, passed=False, cost_usd=cost)


def test_a_session_costs_the_token_counts_of_all_its_replies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    anthropic(monkeypatch, stream(text('Looking.'), stop='end_turn'), stream(use('done', {})))

    attempt = one_session(monkeypatch)

    assert attempt.score == 1
    assert attempt.cost_usd == traced_cost(attempt) == pytest.approx(2 * REPLY_COST)


def test_a_session_with_a_failed_request_has_no_known_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    def respond(httpx, index):
        if index == 0:
            reply = stream(text('Looking.'), stop='end_turn')
            return httpx.Response(200, headers={'content-type': 'text/event-stream'}, content=reply)
        error = {'type': 'error', 'error': {'type': 'api_error', 'message': 'boom'}}
        return httpx.Response(500, json=error)

    _install(monkeypatch, 'anthropic', respond)

    attempt = one_session(monkeypatch)

    assert attempt.reason == 'provider_error'
    assert attempt.cost_usd is None  # the first reply's cost alone would be a lower bound


def test_a_session_that_fails_after_its_replies_still_costs_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    anthropic(monkeypatch, stream(use('done', {})))
    play = screen_runner.play_episode

    def lose_the_sandbox(*args: object, **kwargs: object) -> None:
        play(*args, **kwargs)
        raise SandboxError('lost the sandbox')

    monkeypatch.setattr(screen_runner, 'play_episode', lose_the_sandbox)

    attempt = one_session(monkeypatch)

    assert attempt.reason == 'sandbox_error'
    assert attempt.cost_usd == traced_cost(attempt) == pytest.approx(REPLY_COST)


def test_a_session_whose_harness_reports_no_tokens_has_no_known_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Silent:
        def run(self, session, initial, *, task, budget) -> AgentResult:
            session.step(Action(action_type='done'))
            return AgentResult(trajectory=session.trajectory, termination_reason='completed')

    monkeypatch.setattr(screen_runner, 'session_agent', lambda *args, **kwargs: Silent())
    env = MultiTurnEnvironment(task='Finish', final_verifier_code=PASSES, max_steps=None)
    runner = screen_runner.make_runner(DeepGym(mode='local'), 'openai-tool', prices=PRICES)

    attempt = runner(env, 'test', 1)

    assert attempt.score == 1
    assert attempt.cost_usd is None  # no token count is not a count of zero
