"""A ChatGPT plan that is used up ends a Codex run as an API account with no quota does: the
provider turned the account down, so the run has no verdict, whatever the agent did before.
"""

from __future__ import annotations

import pytest

from tests.agents.test_cli import parser, stream

NO_QUOTA = 'Quota exceeded. Check your plan and billing details.'
# The first as 0.180.0 printed it when a stand-in refused a call with the type
# `usage_limit_reached` (plan-used-up.jsonl). The others are read in that release's source:
# codex-rs/protocol/src/error.rs, and the last in codex-rs/codex-api/src/api_bridge.rs.
PLAN_REFUSALS = [
    'You\u2019ve hit your usage limit. Visit https://chatgpt.com/settings/usage to purchase more '
    'credits or try again later.',
    'You\u2019ve hit your usage limit for one model. Switch to another model now, or try again '
    'later.',
    'Your workspace is out of credits. Add credits to continue.',
    'You hit your spend cap set in your workspace. Increase your spend cap to continue.',
    'You hit your spend cap set by the owner of your workspace. Ask an owner to increase your '
    'spend cap to continue.',
    'To use Codex with your ChatGPT plan, upgrade to Plus: https://chatgpt.com/explore/plus.',
    "You've reached your spend limit. Contact your administrator for more access.",
]


def ending(message: str, *, answered: bool) -> tuple[str | None, str, str | None]:
    """How a run ends whose turn failed with *message*, on its first call or after a command:
    what the reader asks for at once, the run's reason and its error."""
    events = parser('openai')
    if answered:
        assert events.consume(stream('codex')[3]) is None
    asked = events.consume({'type': 'turn.failed', 'error': {'message': message}})
    return asked, events.finish(1, None), events.error


@pytest.mark.parametrize('answered', [False, True], ids=['first-call', 'after-a-command'])
@pytest.mark.parametrize('message', PLAN_REFUSALS)
def test_a_plan_that_is_used_up_ends_a_run_as_no_quota_does(message: str, answered: bool) -> None:
    *reasons, error = ending(message, answered=answered)
    assert reasons == [*ending(NO_QUOTA, answered=answered)[:2]] == ['provider_error'] * 2
    assert error == message


@pytest.mark.parametrize('message', PLAN_REFUSALS)
def test_the_same_words_after_others_are_not_the_providers(message: str) -> None:
    said = f'The tool printed: {message}'
    assert ending(said, answered=True) == ('error', 'error', said)
