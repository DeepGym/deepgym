"""How hard an OpenAI model is asked to think: at the highest effort level that it takes, at one
level that was named, or without one if the model has no levels."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

from deepgym.agents.base import SAFETY_BLOCK_CODES

if TYPE_CHECKING:
    from openai import APIStatusError

    from deepgym.agents.providers import OpenAIEffort

_LEVELS = ('ultra', 'max', 'xhigh', 'high', 'medium', 'low', 'minimal')

# How OpenAI, Azure, xAI and LiteLLM say that a model has no such parameter, and Ollama that it
# does not think at all.
_UNKNOWN = (
    r'(?:(?:unsupported|unknown|unrecognized)(?: request)?|does not support) '
    r'(?:parameter|argument)s?(?: supplied)?\W*reasoning(?:[._]?{setting})?(?![._]?\w)'
    r"|doesn't support `reasoning\.{setting}`"
    r'|`reasoning_{setting}` is not supported'
    r'|does not support thinking'
)

# The codes of OpenAI and of FastAPI for a parameter that lacks the value asked for.
_WRONG_VALUE = ('unsupported_value', 'invalid_value', 'literal_error')

# Two levels side by side, as in a list of those that a server takes.
_LISTED = r'\b({0})\W+(?:(?:or|and)\W+)?({0})\b'.format('|'.join((*_LEVELS, 'none')))

# The setting in a request that an error about another part of it sends back.
_ECHO = r"""effort\\*['"]\s*:\s*\\*['"]\w+"""


class OpenAIMaximum:
    """Resolve the highest effort accepted by this model, once for all attempts of a screen or
    episodes of a job. A model without effort levels is asked without one.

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

        If every level is refused and no refusal says that there is no such setting, the one of
        ``high`` is raised: each server knows that level, so it says what else is wrong.
        """
        import openai

        asked = asked or {}
        levels = (self.only,) if self.only else _LEVELS
        if self.selected:
            levels = levels[levels.index(self.selected) :]
        elif self.no_levels and not self.only:
            levels = ()

        refused: dict[str, openai.APIStatusError] = {}
        has_none = not levels
        for effort in levels:
            try:
                response = create(**kwargs, reasoning={'effort': effort, **asked})
            except openai.APIStatusError as exc:
                if not self.selected and _refused_as_unknown(exc, 'effort'):
                    if self.only:
                        self.no_levels = True
                        raise
                    has_none = True
                    if exc.param:
                        break
                    continue  # In words alone, it can be meant for this one level.
                last = effort == levels[-1] and (self.only or self.selected)
                # Few servers know ultra, and OpenRouter says the same of every bad request.
                unclear = (
                    effort == 'ultra' and self.selected != 'ultra' and _can_be_about(exc, 'effort')
                )
                if last or not (unclear or _refused_level(exc, effort)):
                    raise
                refused[effort] = exc
                continue
            if not self.no_levels:
                self.selected = effort
            return response
        if not has_none:
            raise refused['high']
        self.no_levels = True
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


def _can_be_about(refusal: APIStatusError, setting: str) -> bool:
    """Whether *refusal* can be about this reasoning *setting*: one of a bad request (FastAPI's own
    status for it is 422) that names no other parameter and no safety system. vLLM calls the effort
    ``body.reasoning.effort`` or ``reasoning_effort``, and a server can send a list of the parts.
    A server can also fail on a level that it doesn't know, as LiteLLM 1.83 does for Claude. At
    OpenAI, a 500 is an outage."""
    outage = refusal.status_code == 500 and refusal.request.url.host.endswith('.openai.com')
    if outage or refusal.status_code not in (400, 422, 500) or refusal.code in SAFETY_BLOCK_CODES:
        return False
    named = str(refusal.param or setting).rstrip("']")
    return named.endswith((setting, 'reasoning'))


def _refused_as_unknown(refusal: APIStatusError, setting: Literal['effort', 'summary']) -> bool:
    """Whether *refusal* says that the model has no such reasoning *setting*, and not only that it
    lacks the value asked for. A gateway often says so in words alone."""
    if not _can_be_about(refusal, setting):
        return False
    if refusal.code in ('unsupported_parameter', 'unknown_parameter') and refusal.param:
        return True
    words = _UNKNOWN.format(setting=setting)
    return re.search(words, str(refusal.body), re.IGNORECASE) is not None


def _refused_level(refusal: APIStatusError, level: str) -> bool:
    """Whether *refusal* says that the model lacks the *level* asked for, and not that it has none.
    SGLang, LiteLLM and Ollama name no parameter, but the level, in words of their own. Groq lists
    those that it takes instead. One that names the effort alone can be about the tools: OpenAI's
    chat completions take only one of the two for some models."""
    if not _can_be_about(refusal, 'effort') or _refused_as_unknown(refusal, 'effort'):
        return False
    if refusal.param and refusal.code in _WRONG_VALUE:
        return True
    said = re.sub(_ECHO, '', str(refusal.body))
    if re.search('effort|reasoning', said) and re.search(rf'\b{level}\b', said):
        return True
    named = refusal.param or re.search('effort', said, re.IGNORECASE)
    return bool(named and re.search(_LISTED, said))
