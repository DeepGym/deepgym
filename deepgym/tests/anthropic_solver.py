"""A stand-in for Anthropic's API, for the tests of screens and jobs. It says what its model takes.
The model solves its task, and refuses what it doesn't take in Anthropic's words."""

from __future__ import annotations

from collections.abc import Callable, Collection
from typing import Any, NamedTuple

import pytest

from deepgym import load_environment
from tests.agents.test_api import _install
from tests.sdk_stubs import anthropic_sse, anthropic_tool_sse

LEVELS = ('low', 'medium', 'high', 'xhigh', 'max')


def record(
    max_tokens: int, levels: Collection[str], kinds: Collection[str] | None = ('adaptive',)
) -> dict:
    """What ``GET /v1/models/test`` says if the model takes so many output tokens, *levels* and
    *kinds* of thinking. With None it says nothing of these."""
    takes = {'effort': {'supported': bool(levels), **_supported(LEVELS, levels)}}
    if kinds is not None:
        types = _supported(('adaptive', 'enabled'), kinds)
        takes['thinking'] = {'supported': bool(kinds), 'types': types}
    return {
        **{'type': 'model', 'id': 'test', 'display_name': 'Test', 'max_tokens': max_tokens},
        **{'created_at': '2026-01-01T00:00:00Z', 'capabilities': takes},
    }


def _supported(names: Collection[str], taken: Collection[str]) -> dict:
    return {name: {'supported': name in taken} for name in names}


HAIKU = record(64_000, (), ('enabled',))
"""Claude Haiku 4.5: it has no effort levels, and thinks only up to a number of tokens."""
OPUS_4_5 = record(64_000, LEVELS[:3], ('enabled',))
"""Claude Opus 4.5 has levels, and thinks as Haiku 4.5 does."""
OPUS = record(128_000, LEVELS)


class Ask(NamedTuple):
    """What a request asks the model for."""

    max_tokens: int
    effort: str | None
    thinking: dict | None
    beta: str | None = None


ADAPTIVE = {'type': 'adaptive', 'display': 'summarized'}
UP_TO_63_999 = {'type': 'enabled', 'budget_tokens': 63_999, 'display': 'summarized'}
BETWEEN_CALLS = 'interleaved-thinking-2025-05-14'
"""Without it a model that thinks up to a number of tokens does so only before its first tool
call: https://platform.claude.com/docs/en/build-with-claude/extended-thinking/reference"""


def stand_in(
    monkeypatch: pytest.MonkeyPatch, model: dict, look_up: Callable[[Any], Any] | None = None
) -> list[Ask | None]:
    """Answer for a *model*, and each look-up of it with its record, or with what *look_up* makes of
    the SDK's HTTP package. Return what each request asks for, None for a look-up, as they come."""
    asked: list[Ask | None] = []
    solution = load_environment('fizzbuzz').reference_solution

    def respond(httpx, index):
        if (body := sent[index]['body']) is None:
            asked.append(None)
            return look_up(httpx) if look_up else httpx.Response(200, json=model)
        effort = body.get('output_config', {}).get('effort')
        beta = sent[index]['headers'].get('anthropic-beta')
        asked.append(Ask(body['max_tokens'], effort, body.get('thinking'), beta))
        if why := _refusal(model, asked[-1]):
            error = {'type': 'invalid_request_error', 'message': why}
            return httpx.Response(400, json={'type': 'error', 'error': error})
        ends = any(tool.get('name') == 'done' for tool in body.get('tools', []))
        reply = anthropic_tool_sse('done', {}) if ends else anthropic_sse(solution)
        stream = {'content-type': 'text/event-stream'}
        return httpx.Response(200, headers=stream, content=reply)

    sent = _install(monkeypatch, 'anthropic', respond)
    return asked


def _refusal(model: dict, ask: Ask) -> str | None:
    most, takes = model['max_tokens'], model['capabilities']
    if ask.max_tokens > most:
        return (
            f'max_tokens: {ask.max_tokens} > {most}, which is the maximum allowed number of '
            'output tokens for test'
        )
    kind = (ask.thinking or {}).get('type')
    if kind and 'thinking' in takes and not takes['thinking']['types'][kind]['supported']:
        if kind == 'adaptive':
            return 'adaptive thinking is not supported on this model'
        return (
            '"thinking.type.enabled" is not supported for this model. Use '
            '"thinking.type.adaptive" and "output_config.effort" to control thinking behavior.'
        )
    if kind == 'enabled' and ask.thinking['budget_tokens'] < 1024:
        return 'thinking.enabled.budget_tokens: Input should be greater than or equal to 1024'
    if kind == 'enabled' and ask.thinking['budget_tokens'] >= ask.max_tokens:
        return '`max_tokens` must be greater than `thinking.budget_tokens`.'
    if ask.effort and not takes['effort']['supported']:
        return 'This model does not support the effort parameter.'
    if ask.effort and not takes['effort'][ask.effort]['supported']:
        return f"This model does not support effort level '{ask.effort}'."
    return None
