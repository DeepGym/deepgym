"""What the pinned CLIs printed when the provider failed or refused a model call, replayed.

The recordings are under ``fixtures``, each with a ``PROVENANCE.md`` beside it. The rule
they follow is in :mod:`deepgym.agents.cli_failures`.
"""

from __future__ import annotations

from typing import cast

import pytest

from deepgym.agents.base import Budget
from deepgym.agents.cli import ClaudeCodeAgent, CodexAgent
from deepgym.agents.versions import SUPPORTED_CLIS
from deepgym.models import Observation
from deepgym.session import Session
from tests.agents.test_cli import PRICES, RecordingSession, parser, stream


@pytest.mark.parametrize(
    'provider,filename',
    [
        ('anthropic', 'out-of-credit'),
        ('openai', 'out-of-quota'),
        ('openai', 'plan-used-up'),
        ('openai', 'server-error'),
    ],
)
def test_a_recorded_provider_failure_after_the_first_output_is_a_provider_error(
    provider: str, filename: str
) -> None:
    """What the pinned CLIs print when the account or the plan runs dry, or the provider answers
    with HTTP 500, after the model has acted.

    PROVENANCE.md beside each file says how it was recorded.
    """
    release = SUPPORTED_CLIS[provider]
    events = parser(provider)
    recorded = stream(f'{release.command}/{release.version}/{filename}')
    observed = [events.consume(event) for event in recorded]
    assert set(observed[:-1]) == {None}
    assert observed[-1] == 'provider_error'
    assert events._answered  # the model's own output came first
    assert events.finish(1, None) == 'provider_error'


@pytest.mark.parametrize(
    'agent_type,filename,reason',
    [
        (ClaudeCodeAgent, 'rejected-request', 'setup_error'),
        (CodexAgent, 'rejected-key', 'provider_error'),
    ],
)
def test_a_recorded_refusal_of_the_first_call_ends_with_no_verdict_reason(
    agent_type: type, filename: str, reason: str
) -> None:
    """What the pinned CLIs print when the provider refuses the first model call.

    It refuses Claude Code's request (HTTP 400) and Codex's key (HTTP 401). PROVENANCE.md
    beside each file says how it was recorded.
    """
    agent = agent_type(
        model='fixture-model',
        api_key='secret-fixture',
        allow_model_credentials=True,
        prices=PRICES,
    )
    release = SUPPORTED_CLIS[agent.provider]
    session = RecordingSession(f'{release.command}/{release.version}/{filename}')
    result = agent.run(
        cast(Session, session),
        Observation(content='', step=0),
        task='fix the bug',
        budget=Budget(),
    )
    assert result.termination_reason == reason
    assert result.error and result.error.startswith(('API Error: 400', 'unexpected status 401'))
