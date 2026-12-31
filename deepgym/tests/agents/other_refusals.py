"""What the same servers answer to a request that they refuse for something else than its effort
level, though most of them speak of the effort too."""

from __future__ import annotations

import json

from tests.agents.gateway_refusals import litellm
from tests.agents.test_openai_effort import refusal

ECHOED = "'input': {'model': 'm', 'reasoning': {'effort': 'ultra'}}"
MISSING = (
    "1 validation error:\n  {'type': 'missing', 'loc': ('body', 'input'), 'msg': 'Field required', "
    f'{ECHOED}}}'
)
TOO_LONG = 'Your input exceeds the context window of this model. Please adjust your input.'
WITH_TOOLS = (
    'Function tools with reasoning_effort are not supported for m in /v1/chat/completions. To use '
    "function tools, use /v1/responses or set reasoning_effort to 'none'."
)

NAMED = {
    # LiteLLM 1.116.0, answers of the server behind it
    'wrong-model': (
        400,
        litellm(
            'BadRequestError: OpenAIException - The model `m` does not exist or you do not have '
            'access to it.',
            'model',
        ),
    ),
    'too-long': (
        400,
        litellm(
            'ContextWindowExceededError: litellm.BadRequestError: ContextWindowExceededError: '
            f'OpenAIException - {TOO_LONG}\nmodel=m. context_window_fallbacks=None.',
            'input',
        ),
    ),
    'no-credit': (
        429,
        litellm(
            'RateLimitError: RateLimitError: OpenAIException - You exceeded your current quota, '
            'please check your plan and billing details.',
            code='429',
        ),
    ),
    # Azure's content filter
    'filtered': (
        400,
        {
            'error': {
                'message': "The response was filtered due to the prompt triggering Azure OpenAI's "
                'content management policy.',
                'param': 'prompt',
                'code': 'content_filter',
                'innererror': {'content_filter_result': {'violence': {'severity': 'medium'}}},
            }
        },
    ),
    # Made up, to look like a refusal of the level
    'long-input-that-names-the-level': (
        400,
        refusal(f"{TOO_LONG} It begins with: Think with effort 'ultra'.", 'input'),
    ),
    'too-many-requests-at-the-level': (429, refusal("Too many requests at effort 'ultra'.")),
    'bad-gateway-at-the-level': (502, refusal("No answer at effort 'ultra'.")),
    'overloaded-at-the-level': (503, refusal("Overloaded at effort 'ultra'.")),
    'late-at-the-level': (504, refusal("No answer in time at effort 'ultra'.")),
}
"""Those that can't be about the effort: they name another part of the request, or have the status
of another kind of error."""

UNCLEAR = {
    # OpenAI's chat completions, and LiteLLM 1.116.0 before them
    'not-with-tools': (400, refusal(WITH_TOOLS, 'reasoning_effort')),
    'litellm-not-with-tools': (
        400,
        litellm(f'BadRequestError: OpenAIException - {WITH_TOOLS}', 'reasoning.effort'),
    ),
    'litellm-not-with-tools-unnamed': (
        400,
        litellm(f'BadRequestError: OpenAIException - {WITH_TOOLS}'),
    ),
    # LiteLLM 1.116.0: a model that it has no server for, a setting beside the effort, and what
    # Claude says of its own settings
    'no-deployment': (
        400,
        litellm(
            'BadRequestError: You passed in model=m. There are no healthy deployments for this '
            'model'
        ),
    ),
    'litellm-temperature': (
        400,
        litellm(
            "UnsupportedParamsError: gpt-5 models (including gpt-5-codex) don't support "
            'temperature=0.2. Only temperature=1 is supported unless reasoning.effort resolves to '
            "'none' (gpt-5.1+)."
        ),
    ),
    'litellm-claude-budget': (
        400,
        litellm(
            'BadRequestError: AnthropicException - `max_tokens` must be greater than '
            '`thinking.budget_tokens`.'
        ),
    ),
    'litellm-claude-thinking': (
        400,
        litellm(
            'BadRequestError: AnthropicException - "thinking.type.enabled" is not supported for '
            'this model. Use "thinking.type.adaptive" and "output_config.effort" to control '
            'thinking behavior.'
        ),
    ),
    # OpenAI, a prompt that it takes for an attempt to read the reasoning
    'flagged': (
        400,
        refusal(
            'Invalid prompt: your prompt was flagged as potentially violating our usage policy. '
            'Please try again with a different prompt: '
            'https://platform.openai.com/docs/guides/reasoning#advice-on-prompting',
            code='invalid_prompt',
        ),
    ),
    # vLLM 0.20.0, which sends the request back in it, and LiteLLM 1.111.1 before that
    'missing-field': (400, refusal(MISSING, code=400)),
    'missing-field-in-json': (400, refusal(json.dumps({'reasoning': {'effort': 'ultra'}}))),
    'litellm-missing-field': (
        400,
        litellm(f'BadRequestError: Hosted_vllmException - {json.dumps(refusal(MISSING))}'),
    ),
    # Made up, to look like a refusal of the level
    'not-at-this-address': (
        400,
        refusal('reasoning_effort stays low here. For high, use /v1/responses.'),
    ),
    'not-with-streaming': (400, refusal('No streaming with it.', 'reasoning.effort')),
    'a-value-of-another-setting': (400, refusal('Unsupported value', code='unsupported_value')),
    'levels-of-another-setting': (
        400,
        refusal("Verbosity of reasoning models: expected one of 'low', 'medium', 'high'."),
    ),
    'a-longer-word': (400, refusal('The effort of ultrafast models is fixed.')),
    'the-max-of-something-else': (400, refusal('The prompt is too long: 4096 tokens at max.')),
    'down': (500, refusal('Internal error')),
}
"""Those that don't say which part of the request is wrong, or that name the effort for something
else than its level."""
