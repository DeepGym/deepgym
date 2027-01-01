"""The most that a job asks its model for, found out once: all its episodes ask alike."""

from __future__ import annotations

from functools import partial
from typing import Any

from deepgym.agents.providers import SDK_RETRIES, OpenAIMaximum
from deepgym.screen_effort import LOOK_S, anthropic_limits
from deepgym.shared_lookup import shared_lookup


class JobMaximum:
    """The highest effort and the most output that the *model* of a job takes.

    Attributes:
        openai: Finds the effort of one of OpenAI's as it asks. These need no output limit.
        anthropic: Looks up, at the first call, what one of Anthropic's takes.
    """

    def __init__(self, model: str) -> None:
        self.openai = OpenAIMaximum()
        self.anthropic = shared_lookup(partial(_anthropic_maximum, model))


def _anthropic_maximum(model: str) -> dict[str, Any]:
    """The most that *model* takes, as the settings of the agents that ask it. None of them if
    Anthropic, or a gateway in its place, does not tell. The agents then ask for what most models
    take: one that takes less refuses it, and says why."""
    try:
        _, levels, tokens, thinking = anthropic_limits(model, within_s=LOOK_S, retries=SDK_RETRIES)
    except Exception:  # A gateway can answer anything, and its model still work.
        return {}
    return {'effort': next(iter(levels), None), 'max_tokens': tokens, 'thinking_tokens': thinking}
