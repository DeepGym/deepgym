"""How hard an OpenAI model is asked to think: at the highest effort level that it takes, at one
level that was named, or without one if the model has no levels."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from openai import BadRequestError

    from deepgym.agents.providers import OpenAIEffort

_LEVELS = ('ultra', 'max', 'xhigh', 'high', 'medium', 'low', 'minimal')

# How OpenAI, Azure, xAI and LiteLLM say that a model has no such parameter, and Ollama that it
# does not think at all.
_UNKNOWN = (
    r'(?:(?:unsupported|unknown|unrecognized)(?: request)?|does not support) '
    r'(?:parameter|argument)s?(?: supplied)?\W*reasoning(?:[._]?{setting})?(?![._]?\w)'
    r"|doesn't support `reasoning\.{setting}`"
    r'|does not support thinking'
)


class OpenAIMaximum:
    """Resolve the highest effort accepted by this model, once for this screen run. A model
    without effort levels is asked without one.

    Args:
        only: Ask for this level instead, and never without it.
    """

    def __init__(self, only: OpenAIEffort | None = None) -> None:
        self.only = only
        self.selected: str | None = None
        self.no_levels = False
        """Whether the model has turned out to have none."""
        self._no_summary = False

    def request(
        self, create: Callable[..., Any], *, asked: dict[str, str] | None = None, **kwargs: Any
    ) -> Any:
        """Call *create* at the highest effort the model takes, with any other reasoning
        settings *asked* beside it.

        One that got an answer is where the next request starts, and can still be refused
        then: a gateway's page answers a request at any effort. The first answer decides whether
        the model has levels at all, as a gateway can pass each request on to another server.
        """
        import openai

        asked = asked or {}
        levels = (self.only,) if self.only else _LEVELS
        if self.selected:
            levels = levels[levels.index(self.selected) :]
        elif self.no_levels and not self.only:
            levels = ()

        for effort in levels:
            try:
                response = create(**kwargs, reasoning={'effort': effort, **asked})
            except openai.BadRequestError as exc:
                if not self.selected and _refused_as_unknown(exc, 'effort'):
                    if not exc.param and effort != levels[-1]:
                        continue  # In words alone, it can be meant for this one level.
                    self.no_levels = True
                    if self.only:
                        raise
                    break
                if exc.param != 'reasoning.effort' or exc.code not in {
                    'unsupported_value',
                    'invalid_value',
                }:
                    raise
                if effort == levels[-1]:
                    raise
                continue
            if not self.no_levels:
                self.selected = effort
            return response
        return self._without_level(create, asked, kwargs)

    def _without_level(
        self, create: Callable[..., Any], asked: dict[str, str], kwargs: dict[str, Any]
    ) -> Any:
        """Call *create* without an effort, and without a summary if the model has none either."""
        import openai

        if asked and not self._no_summary:
            try:
                return create(**kwargs, reasoning=asked)
            except openai.BadRequestError as exc:
                if not _refused_as_unknown(exc, 'summary'):
                    raise
                self._no_summary = True
        return create(**kwargs)


def _refused_as_unknown(refusal: BadRequestError, setting: Literal['effort', 'summary']) -> bool:
    """Whether *refusal* says that the model has no such reasoning *setting*, and not only that it
    lacks the value asked for. A gateway often says so in words alone."""
    if not str(refusal.param or setting).endswith((setting, 'reasoning')):
        return False  # It is about another parameter, whatever its words quote.
    if refusal.code in ('unsupported_parameter', 'unknown_parameter') and refusal.param:
        return True
    words = _UNKNOWN.format(setting=setting)
    return re.search(words, str(refusal.body), re.IGNORECASE) is not None
