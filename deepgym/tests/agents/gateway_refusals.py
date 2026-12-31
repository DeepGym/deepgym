"""What vLLM, SGLang, LiteLLM, Ollama, FastAPI and OpenRouter answer to a request for an effort
level that they don't take."""

from __future__ import annotations

import json

from tests.agents.test_openai_effort import refusal


def _checked(place: str, takes: str) -> str:
    """How a server's check of the request words it that the setting at *place* only *takes* some
    levels, and ``ultra`` is none of them."""
    return (
        f"{{'type': 'literal_error', 'loc': {place}, 'msg': \"Input should be {takes}\", "
        f"'input': 'ultra', 'ctx': {{'expected': \"{takes}\"}}}}"
    )


TUPLE = "('body', 'reasoning', 'effort')"
UP_TO_MAX = "'none', 'minimal', 'low', 'medium', 'high', 'xhigh' or 'max'"
SGLANG = _checked(TUPLE, "'low', 'medium' or 'high'")
FASTAPI = {
    'type': 'literal_error',
    'loc': ['body', 'reasoning', 'effort'],
    'msg': "Input should be 'low', 'medium' or 'high'",
    'input': 'ultra',
    'ctx': {'expected': "'low', 'medium' or 'high'"},
}
OPENAI = refusal(
    "Unsupported value: 'ultra' is not supported with the 'm' model. "
    "Supported values are: 'minimal', 'low', 'medium', and 'high'.",
    'reasoning.effort',
    'unsupported_value',
)


def litellm(said: str, param: str | None = None, code: str = '400') -> dict:
    end = "LiteLLM: model group 'm' failed with the error above. No fallback was attempted."
    return refusal(f'litellm.{said}\n\n{end}', param, code)


REFUSED = {
    # vLLM 0.36.0, entrypoints/serve/exception_handling/handlers/validation.py
    'vllm': (
        'max',
        400,
        refusal(
            f'1 validation error:\n  {_checked(repr("body.reasoning.effort"), UP_TO_MAX)}',
            'body.reasoning.effort',
            400,
        ),
    ),
    # vLLM 0.36.0, entrypoints/openai/parser/harmony_utils.py
    'vllm-gpt-oss': (
        'high',
        400,
        refusal(
            "reasoning_effort='ultra' is not supported by Harmony. Supported values are: high, "
            'medium, low. (parameter=reasoning_effort)',
            'reasoning_effort',
            400,
        ),
    ),
    # vLLM 0.20.0, entrypoints/openai/server_utils.py
    'vllm-0.20': (
        'max',
        400,
        refusal(f'1 validation error:\n  {_checked(TUPLE, UP_TO_MAX)}', code=400),
    ),
    # SGLang 0.5.9, srt/entrypoints/http_server.py
    'sglang-0.5': (
        'high',
        400,
        refusal(
            f'1 validation error:\n  {SGLANG}\n\n  File "http_server.py", line 1, in '
            f'v1_responses_request\n    POST /v1/responses [{SGLANG}]',
            code=400,
        ),
    ),
    # LiteLLM 1.116.0, llms/anthropic/chat/transformation.py
    'litellm-claude': (
        'max',
        400,
        litellm(
            "BadRequestError: Invalid reasoning_effort: 'ultra'. Must be one of: 'minimal', "
            "'low', 'medium', 'high', 'xhigh', 'max', 'none'"
        ),
    ),
    # LiteLLM 1.116.0, llms/vertex_ai/gemini/vertex_and_google_ai_studio_gemini.py
    'litellm-gemini': (
        'high',
        400,
        litellm(
            "UnsupportedParamsError: Invalid `reasoning_effort`: 'ultra'. Must be one of: "
            "'minimal', 'low', 'medium', 'high', 'none', 'disable'. To drop this param, set "
            '`litellm.drop_params = True` or pass in `(.., drop_params=True)` in the request - '
            'https://docs.litellm.ai/docs/completion/drop_params'
        ),
    ),
    # LiteLLM 1.116.0, llms/openai/chat/gpt_reasoning_transformation.py
    'litellm-gpt': (
        'medium',
        400,
        litellm(
            'UnsupportedParamsError: reasoning.effort=ultra is not supported for m. To drop '
            'unsupported params set `litellm.drop_params = True`'
        ),
    ),
    # LiteLLM 1.116.0, what the server behind it said and the parameter that this one named
    'litellm-openai': (
        'high',
        400,
        litellm(
            f'BadRequestError: OpenAIException - {OPENAI["error"]["message"]}', 'reasoning.effort'
        ),
    ),
    # LiteLLM 1.111.1, the whole answer of the server behind it as text
    'litellm-1.111-openai': (
        'high',
        400,
        litellm(f'BadRequestError: OpenAIException - {json.dumps(OPENAI)}'),
    ),
    # LiteLLM 1.116.0, before a server built with FastAPI
    'litellm-fastapi': (
        'high',
        422,
        litellm(
            f'BadRequestError: Hosted_vllmException - {json.dumps({"detail": [FASTAPI]})}',
            code='422',
        ),
    ),
    # FastAPI 0.136.3, exception_handlers.py
    'fastapi': ('high', 422, {'detail': [FASTAPI]}),
    # Ollama 0.32.0, openai/responses.go. Its newer releases take every level.
    'ollama-0.32': (
        'max',
        400,
        refusal(
            'invalid reasoning value: "ultra" (must be "high", "medium", "low", "max", or "none")'
        ),
    ),
    # OpenRouter's API description of December 2026: the levels that it takes, and the one answer
    # that POST /responses gives to any bad request
    'openrouter': (
        'max',
        400,
        {
            'error': {'code': 'invalid_prompt', 'message': 'Invalid Responses API request'},
            'metadata': {'raw': '[{"code":"invalid_value","path":["reasoning","effort"]}]'},
        },
    ),
    # LiteLLM 1.116.0, which means this one level, though it doesn't say so
    'litellm-mistral': (
        'max',
        400,
        litellm(
            "UnsupportedParamsError: mistral does not support parameters: ['reasoning_effort'], "
            "for model=m, since the Mistral API takes it only as a level such as 'high'"
        ),
    ),
    # SGLang 1.0.1, mistral_utils.py, when the server was started with a level of its own
    'sglang-mistral': (
        'low',
        400,
        refusal(
            'reasoning_effort=ultra conflicts with chat_template_kwargs.reasoning_effort=low.',
            code=400,
        ),
    ),
    # Groq, as users quote it
    'groq': (
        'high',
        400,
        {'error': {'message': '`reasoning_effort` must be one of `low`, `medium`, or `high`'}},
    ),
    # OpenRouter's POST /chat/completions through LiteLLM, as users quote it
    'litellm-openrouter': (
        'xhigh',
        400,
        litellm(
            'BadRequestError: OpenrouterException - {"error":{"message":"reasoning_effort: Invalid '
            'option: expected one of \\"xhigh\\"|\\"high\\"|\\"medium\\"|\\"low\\"|\\"minimal\\"|'
            '\\"none\\"","code":400}}'
        ),
    ),
    # Made up: OpenAI's codes without a word on the level, lists of two levels, and a server's own
    # handler of what FastAPI found
    'unsupported': ('high', 400, refusal('No.', 'reasoning.effort', 'unsupported_value')),
    'invalid': ('high', 400, refusal('No.', 'reasoning.effort', 'invalid_value')),
    'listed': ('high', 400, refusal('Supported values are low and high.', 'reasoning')),
    'listed-with-none': ('high', 400, refusal("reasoningEffort should be 'high' or 'none'")),
    'fastapi-as-an-error': (
        'medium',
        422,
        refusal("Input should be 'medium'", FASTAPI['loc'], 'literal_error'),
    ),
}
"""The highest level that each server takes, and what it answers to a request at ``ultra``."""
