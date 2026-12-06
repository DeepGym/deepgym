"""Read the token usage a Claude Code or Codex CLI reports in its JSON events."""

from __future__ import annotations

from pydantic import JsonValue

from deepgym.json_reading import json_dict
from deepgym.traces.schema import Usage


def _tokens(data: dict[str, JsonValue], key: str, *, optional: bool = False) -> int:
    value = data.get(key, 0 if optional else None)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f'{key} must be a non-negative integer')
    return value


def token_usage(data: dict[str, JsonValue], provider: str) -> Usage:
    codex = provider == 'openai'
    cached = _tokens(
        data, 'cached_input_tokens' if codex else 'cache_read_input_tokens', optional=True
    )
    written = _tokens(
        data, 'cache_write_input_tokens' if codex else 'cache_creation_input_tokens', optional=True
    )
    input_tokens = _tokens(data, 'input_tokens')
    if codex:
        # Codex counts the cached and the cache-written tokens inside input_tokens.
        input_tokens -= cached + written
        if input_tokens < 0:
            raise ValueError('cached and cache-written input tokens exceed input_tokens')
    return Usage(
        input_tokens=input_tokens,
        output_tokens=_tokens(data, 'output_tokens'),
        cache_read_tokens=cached,
        cache_write_tokens=written,
        # A part of output_tokens, which only Codex reports.
        reasoning_tokens=(
            _tokens(data, 'reasoning_output_tokens')
            if codex and 'reasoning_output_tokens' in data
            else None
        ),
    )


def result_usage(result: dict[str, JsonValue]) -> Usage | None:
    """Read the run's token totals so far from a Claude Code result; None when it has none.

    ``modelUsage`` counts every model call of the run by model, a subagent's included.
    ``usage`` is one turn of the main thread, and a run whose subagent ran in the background
    has a result for each of its turns, so it is read only from a result without
    ``modelUsage``.
    """
    by_model = result.get('modelUsage')
    if by_model is None:
        usage = result.get('usage')
        return None if usage is None else token_usage(json_dict(usage, 'result usage'), 'anthropic')
    models = (
        json_dict(model, 'model usage') for model in json_dict(by_model, 'modelUsage').values()
    )
    return sum(
        (
            Usage(
                input_tokens=_tokens(model, 'inputTokens'),
                output_tokens=_tokens(model, 'outputTokens'),
                cache_read_tokens=_tokens(model, 'cacheReadInputTokens', optional=True),
                cache_write_tokens=_tokens(model, 'cacheCreationInputTokens', optional=True),
            )
            for model in models
        ),
        Usage(),
    )
