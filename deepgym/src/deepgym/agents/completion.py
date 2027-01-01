"""Ask a model for one reply to a prompt: a single-turn environment's answer.

The prompt is the only user message. The reply streams at the model's maximum output, at
the harnesses' default effort, with no time limit, and is kept whole as the provider
sent it (what arrived of it, marked ``status: incomplete``, if it never completed),
with why it stopped. Only a reply that ended on its own (``completed``) is a whole
answer. One cut off at the model's output limit (``output_limit``), refused or withheld
by a content filter (``refusal``), blocked by the provider's safety system after its own
output began (``safety_check``), or broken by unreadable output (``error``) is the
policy's own: graded a fail without running the verifier. One the provider or network
broke, or the safety system blocked before that (``provider_error``), or whose request was
refused (``setup_error``: a bad model or request), is nothing the policy did, so it gets no
verdict.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, JsonValue

from deepgym.agents.base import (
    Budget,
    BudgetTracker,
    TerminationReason,
    provider_failed,
    safety_block,
)
from deepgym.agents.providers import (
    ANTHROPIC_MAX_TOKENS,
    OUTPUT_BLOCKED,
    OWN_STOPS,
    SDK_RETRIES,
    AnthropicEffort,
    NoResponseError,
    OpenAIEffort,
    OpenAIMaximum,
    anthropic_client,
    anthropic_incomplete,
    anthropic_message,
    anthropic_stop,
    anthropic_thinking,
    api_error,
    broke_the_stream,
    has_output,
    openai_blocked,
    openai_incomplete,
    openai_response,
)
from deepgym.models import RunResult

_OPENAI_INCOMPLETE: dict[str, TerminationReason] = {
    'max_output_tokens': 'output_limit',
    'content_filter': 'refusal',
}
_OPENAI_FINISHED = frozenset({'completed', 'incomplete', 'failed', 'cancelled'})
_NO_VERDICT = frozenset({'provider_error', 'setup_error'})


class Reply(BaseModel):
    """A model's reply to one prompt, whole or not, and why it ended."""

    model_config = ConfigDict(frozen=True)

    response: dict[str, JsonValue]
    """The provider's response as received, usage included; empty if none came back."""

    text: str
    """The reply's text."""

    stop_reason: str | None
    """The provider's own stop or finish reason, if it gave one."""

    termination: TerminationReason
    """``completed`` for a whole answer; otherwise why it is not one (see the module)."""

    error: str | None = None
    """Why the reply is not a whole answer."""


def anthropic_reply(
    model: str,
    prompt: str,
    *,
    effort: AnthropicEffort | None = 'max',
    max_tokens: int = ANTHROPIC_MAX_TOKENS,
    thinking_tokens: int | None = None,
) -> Reply:
    """Stream one Anthropic reply to *prompt* at the maximum output and effort. The settings are
    those of :class:`~deepgym.agents.api.AnthropicToolAgent`.

    Raises:
        ImportError: If the optional anthropic extra is absent.
    """
    import anthropic

    client = anthropic_client(max_retries=SDK_RETRIES)
    try:
        response = anthropic_message(
            client,
            BudgetTracker(Budget(max_turns=None, max_seconds=None)),
            None,
            model=model,
            max_tokens=max_tokens,
            **anthropic_thinking(effort, thinking_tokens),
            messages=[{'role': 'user', 'content': prompt}],
            timeout=None,
        )
    except anthropic.APIError as exc:
        return _unanswered(exc, f'Anthropic {api_error(exc)}')
    finally:
        client.close()
    return anthropic_answer(response)


def anthropic_answer(response: dict[str, Any]) -> Reply:
    """The reply that *response* is, a message of Anthropic's: whole, or marked incomplete as
    :func:`~deepgym.agents.providers.anthropic_message` marks one."""
    text = ''.join(part['text'] for part in response.get('content', []) if part['type'] == 'text')
    stop = response.get('stop_reason')
    if incomplete := anthropic_incomplete(response):
        reason, error = incomplete
        if reason == 'error' and not has_output(response):
            reason = 'setup_error'
    else:
        reason = anthropic_stop(stop)
        if reason == 'token_limit':  # the reply's own stop, by the name a single reply gives it
            reason = 'output_limit'
        error = None if reason == 'completed' else f'Reply stopped: {stop}'
    return Reply(response=response, text=text, stop_reason=stop, termination=reason, error=error)


def openai_reply(model: str, prompt: str, *, effort: OpenAIEffort | OpenAIMaximum = 'max') -> Reply:
    """Stream one OpenAI Responses reply to *prompt* with no output limit, at maximum effort.

    Raises:
        ImportError: If the optional openai extra is absent.
    """
    import openai

    client = openai.OpenAI(max_retries=SDK_RETRIES)
    try:
        stream = openai_response(
            client, effort, model=model, input=prompt, stream=True, timeout=None
        )
    except openai.APIError as exc:
        client.close()
        return _unanswered(exc, f'OpenAI {api_error(exc)}')
    response: dict[str, Any] = {}
    deltas: list[str] = []
    began = False  # an item of the model's own output, which may be reasoning before any text
    failure: Exception | None = None
    with client, stream:
        try:
            for event in stream:
                if event.type == 'response.output_text.delta':
                    deltas.append(event.delta)
                elif event.type == 'response.output_item.added':
                    began = True
                elif snapshot := getattr(event, 'response', None):
                    response = snapshot.model_dump(exclude_none=True)
        # Anything raised while reading (a transport error, an error event) ends the reply. An
        # event names its error under `error` (OpenAI's forum, topic 1358301; openai-python issue
        # 2699; Codex's sse/responses.rs), not at its top level as the API reference shows it.
        except Exception as exc:  # noqa: BLE001
            failure = exc
    if failure is None and response.get('status') == 'completed' and 'output' not in response:
        failure = NoResponseError('the response lacks its output')
    answered = began or any(deltas)
    if failure is not None or response.get('status') not in _OPENAI_FINISHED:
        return _cut(response, ''.join(deltas), failure, answered=answered)
    parts = [
        part
        for item in response.get('output', [])
        if item['type'] == 'message'
        for part in item.get('content', [])
    ]
    # A gateway can send a null for no text.
    text = ''.join(part.get('text', '') for part in parts if part['type'] == 'output_text')
    details = response.get('incomplete_details') or {}
    stop = details.get('reason') or response['status']
    if incomplete := openai_incomplete(response, answered=answered):
        reason, error = incomplete
        if reason in OWN_STOPS:  # the reply's own stop, by the name a single reply gives it
            reason = _OPENAI_INCOMPLETE.get(stop, 'error')
    elif any(part['type'] == 'refusal' for part in parts):
        reason, error = 'refusal', 'Reply refused'
    else:
        reason, error = 'completed', None
    return Reply(response=response, text=text, stop_reason=stop, termination=reason, error=error)


def unanswered_result(reply: Reply) -> RunResult:
    """Grade *reply*, which is not a whole answer, without running the verifier.

    The policy's own reply (cut off at its output limit, refused, blocked after its own
    output began, unreadable) fails with a verdict, ``truncated`` when it was cut off; one
    the provider broke or never answered gets no verdict.
    """
    no_verdict = reply.termination in _NO_VERDICT
    return RunResult(
        score=0.0,
        passed=False,
        output=f'Not graded: {reply.error}',
        stderr='',
        exit_code=1,
        execution_time_ms=0.0,
        sandbox_id='none',
        error_type=reply.termination if no_verdict else None,
        truncated=reply.termination == 'output_limit',
    )


def _unanswered(exc: Exception, error: str) -> Reply:
    """A request that got no reply: the provider's or network's failure, else a bad request,
    unless the provider's filter held the reply back."""
    ours: TerminationReason = 'error' if OUTPUT_BLOCKED in error else 'setup_error'
    reason: TerminationReason = 'provider_error' if provider_failed(exc) else ours
    if openai_blocked(exc):
        reason, error = safety_block(error, answered=False)
    return Reply(response={}, text='', stop_reason=None, termination=reason, error=error)


def _cut(
    response: dict[str, Any], text: str, failure: Exception | None, *, answered: bool
) -> Reply:
    """An OpenAI stream that ended before its response finished, as Anthropic's are marked.

    It is the provider's failure if it just ended or a failure tells so (see
    :func:`~deepgym.agents.providers.broke_the_stream`), else the policy's (output the SDK
    can't read). One its safety system blocked turns on whether the model's
    own output had begun (*answered*, see :func:`~deepgym.agents.base.safety_block`).
    """
    details: dict[str, JsonValue] = {
        'reason': 'Response stream ended before completion',
        'provider': True,
    }
    if failure is not None:
        details = {
            'reason': f'Response stream failed: {type(failure).__name__}',
            'detail': str(failure),
            'provider': broke_the_stream(failure),
        }
    own: TerminationReason = 'error' if answered else 'setup_error'
    reason: TerminationReason = 'provider_error' if details['provider'] else own
    error = details['reason']
    if openai_blocked(failure):
        why = f'Response stream failed: {api_error(failure)}'
        reason, error = safety_block(why, answered=answered)
    partial = {**response, 'status': 'incomplete', 'incomplete_details': details}
    return Reply(response=partial, text=text, stop_reason=None, termination=reason, error=error)
