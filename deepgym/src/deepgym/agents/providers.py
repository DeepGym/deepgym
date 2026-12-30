"""Provider request plumbing shared by the host-side agents: accounting and response guards.

USD enforcement uses returned usage and caller-supplied prices, so one response can
overshoot the cap. Only a complete response is ever acted on: an Anthropic stream must
reach message_stop, and its tool calls run only if it stopped for them; an OpenAI response
must have status completed.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

from deepgym.agents.base import (
    Budget,
    BudgetTracker,
    Cost,
    TerminationReason,
    TokenPrices,
    Usage,
    provider_failed,
    safety_block,
)
from deepgym.json_reading import whole_json, whole_text

if TYPE_CHECKING:
    from anthropic import Anthropic

# The SDK retries connection drops, 429s and 5xx with backoff; one blip shouldn't end an
# hours-long episode. A retried request may be billed twice; usage counts only answers.
SDK_RETRIES = 4
ANTHROPIC_MAX_TOKENS = (
    128_000  # Opus 5.5's maximum output (the API states it); streamed, as the SDK requires
)

AnthropicEffort = Literal['low', 'medium', 'high', 'xhigh', 'max']
OpenAIEffort = Literal['none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max']

ANTHROPIC_HOST = 'api.anthropic.com'

SAFETY_BLOCK_CODES = ('cyber_policy', 'bio_policy', 'misalignment_policy_violation')
"""The error codes OpenAI gives a request its safety system blocked, for cybersecurity, for
biology and for what the agent did: in a failed response, a refused request (HTTP 400, or 403
for the agent's actions) or an error event of a stream."""

# The date a dated snapshot of a model ends in: 'claude-x-20260101', 'gpt-x-2026-01-01'.
SNAPSHOT_DATE = re.compile(r'-\d{4}(?:-\d{2}-\d{2}|\d{4})$')


def same_model(requested: str, served: str) -> bool:
    """Whether *served*, the model id a reply names, is the model *requested*.

    That is the same id, whatever its case, or a dated snapshot of it
    (``claude-x-20260101`` for ``claude-x``). A ``[1m]`` at the end of *requested* is
    Claude Code's own way to ask for a longer context window, not part of the id. Any
    other name is another model, a CLI's short alias such as ``opus`` included: request
    the provider's model id.
    """
    wanted, served = requested.lower().removesuffix('[1m]'), served.lower()
    return wanted in (served, SNAPSHOT_DATE.sub('', served))


def anthropic_client(**options: Any) -> Anthropic:
    """Make an Anthropic client that names the configured workspace on every request.

    A key that belongs to a user, not to one workspace, is accepted only with the
    workspace named: when ``ANTHROPIC_WORKSPACE_ID`` is set, the client sends it as the
    ``anthropic-workspace-id`` header, next to any ``default_headers`` given; a workspace
    named there is the one sent. A client for another endpoint is not given it here: the
    workspace goes with the Anthropic key and is no business of that endpoint. The
    endpoint looked at is the ``base_url`` given or, without one, the ``ANTHROPIC_BASE_URL``
    the SDK reads; the endpoint an SDK login profile names is not looked at. A client that
    signs in with such a profile also gets a workspace header from the SDK itself,
    wherever it points: the profile's workspace or, when it names none,
    ``ANTHROPIC_WORKSPACE_ID``. Where this helper adds the header too, its value is sent.

    Args:
        **options: ``anthropic.Anthropic`` keyword arguments.

    Returns:
        The client.

    Raises:
        ImportError: If the optional anthropic extra is absent.
    """
    from anthropic import Anthropic

    # Stripped: padding, which a .env loader can leave, is no legal header value.
    workspace = os.getenv('ANTHROPIC_WORKSPACE_ID', '').strip()
    base_url = options.get('base_url')
    if base_url is None:  # as the SDK does
        base_url = os.getenv('ANTHROPIC_BASE_URL')
    if workspace and (base_url is None or urlsplit(str(base_url)).hostname == ANTHROPIC_HOST):
        options['default_headers'] = {
            'anthropic-workspace-id': workspace,
            **(options.get('default_headers') or {}),
        }
    return Anthropic(**options)


def signs_requests(provider: Literal['anthropic', 'openai']) -> bool:
    """Whether the *provider*'s SDK has something here to sign its requests with: the API key, or
    another way it knows, such as ``ANTHROPIC_AUTH_TOKEN``, a header of one's own or a login
    profile. False is certain: the SDK sends no request that nothing signs.

    Raises:
        ImportError: If the SDK is absent.
    """
    if provider == 'anthropic':
        from anthropic import AnthropicError

        try:
            client = anthropic_client(max_retries=SDK_RETRIES)
        except AnthropicError:  # a broken login profile, say: a request tells what is wrong
            return True
        with client:
            headers = {name.lower() for name in client.default_headers}
            # A login profile signs each request as it goes out. An older SDK knows none.
            later = getattr(client, 'credentials', None)
            return bool(headers & {'authorization', 'x-api-key'} or later)
    import openai

    try:
        openai.OpenAI(max_retries=SDK_RETRIES).close()
    except openai.OpenAIError:  # its client does not start without one
        return False
    return True


class OpenAIMaximum:
    """Resolve the highest effort accepted by this model, once for this screen run."""

    def __init__(self) -> None:
        self.selected: str | None = None

    def request(
        self, create: Callable[..., Any], *, asked: dict[str, str] | None = None, **kwargs: Any
    ) -> Any:
        """Call *create* at the highest effort the model takes, with any other reasoning
        settings *asked* beside it.

        One that got an answer is where the next request starts, and can still be refused
        then: a gateway's page answers a request at any effort.
        """
        import openai

        asked = asked or {}
        efforts = ('ultra', 'max', 'xhigh', 'high', 'medium', 'low', 'minimal')

        for effort in efforts[efforts.index(self.selected or 'ultra') :]:
            try:
                response = create(**kwargs, reasoning={'effort': effort, **asked})
            except openai.BadRequestError as exc:
                if exc.param != 'reasoning.effort' or exc.code not in {
                    'unsupported_value',
                    'invalid_value',
                }:
                    raise
                if effort == 'minimal':
                    raise
                continue
            self.selected = effort
            return response
        raise AssertionError('unreachable')


def openai_response(
    client: Any,
    effort: OpenAIEffort | OpenAIMaximum | None,
    *,
    summary: bool = False,
    **kwargs: Any,
) -> Any:
    """Ask OpenAI for a response at *effort*, with a summary of its reasoning if *summary*.

    A summary is off by default: an organization OpenAI has not verified gets a 400 for one
    (see :func:`summary_refused`).
    """
    asked = {'summary': 'auto'} if summary else {}
    if isinstance(effort, OpenAIMaximum):
        return effort.request(client.responses.create, asked=asked, **kwargs)
    if effort or asked:
        kwargs['reasoning'] = {**({'effort': effort} if effort else {}), **asked}
    return client.responses.create(**kwargs)


class NoResponseError(ConnectionError):
    """A model call got an answer that is none of the API's, such as a gateway's page, or a
    response without a part that the API always sends."""

    def __init__(
        self, why: str = 'the answer is not a response; check for a proxy or gateway in between'
    ) -> None:
        super().__init__(why)
        self.body = {'message': why}  # where the SDKs' errors have theirs


def openai_message(
    client: Any, effort: OpenAIEffort | OpenAIMaximum | None, **request: Any
) -> dict[str, Any]:
    """Return the whole response OpenAI gives to *request* (see :func:`openai_response`), without
    half a character in it (see :func:`~deepgym.json_reading.whole_json`).

    Raises:
        NoResponseError: Something else came back, under an HTTP 200.
    """
    try:
        answer = openai_response(client, effort, **request)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:  # an empty or broken body
        raise NoResponseError from exc
    if not hasattr(answer, 'model_dump'):  # the SDK hands on a page as its text, for one
        raise NoResponseError
    return whole_json(answer.model_dump(exclude_none=True))


def check_parts(response: dict[str, Any]) -> None:
    """Check that a completed OpenAI *response* has what an agent can't go on without.

    Raises:
        NoResponseError: It lacks its id, output or token usage. The model writes none of them.
    """
    lacks = [part for part in ('id', 'output') if part not in response]
    if response_usage(response, 'openai') is None:
        lacks.append('usage')
    if lacks and response.get('status') == 'completed':
        raise NoResponseError(f'the response lacks its {" and ".join(lacks)}')


def broke_the_stream(failure: Exception) -> bool:
    """Whether *failure*, raised while a model's stream was read, is the provider's or a
    gateway's: one that :func:`~deepgym.agents.base.provider_failed` names, bytes that are no
    UTF-8 (a page in another encoding), an emoji cut in two inside a tool call's input or an
    event without its parts. The model writes none of these: half a character of its own is an
    escape in the input's JSON. Its own is a tool call's input that the SDK can't parse, any
    other ValueError."""
    return isinstance(failure, UnicodeError | AttributeError) or provider_failed(failure)


def summary_refused(exc: BaseException) -> bool:
    """Whether OpenAI refused the reasoning summary a request asked for, as it does for an
    organization it has not verified: a 400 whose ``param`` is ``reasoning.summary``, the
    provider's own field for it. That is the harness's setting, not the policy's doing, so
    a run it ends, at whatever turn, has no verdict. Any other 400 keeps its ending, even one
    whose message mentions a summary.
    """
    return (
        getattr(exc, 'status_code', None) == 400
        and getattr(exc, 'param', None) == 'reasoning.summary'
    )


def anthropic_thinking(effort: AnthropicEffort | None) -> dict[str, Any]:
    """Request settings for adaptive thinking at *effort*; none at all when it is None."""
    if effort is None:
        return {}
    return {
        'thinking': {'type': 'adaptive', 'display': 'summarized'},
        'output_config': {'effort': effort},
    }


def _snapshot(stream: Any) -> Any:
    """The accumulated message, or None when no message_start arrived (the SDK asserts then)."""
    try:
        return stream.current_message_snapshot
    except AssertionError:
        return None


def unresolved_usage(
    tracker: BudgetTracker, data: object, provider: Literal['anthropic', 'openai']
) -> None:
    """Keep the usage an unfinished response reported, if any (a failed one may carry
    none), as part of what it used, with the total bill marked unresolved."""
    usage: Usage | None = None
    if isinstance(data, dict):
        with contextlib.suppress(KeyError, TypeError, ValueError):
            usage = _anthropic_usage(data) if provider == 'anthropic' else _openai_usage(data)
    unresolved = f'unfinished {provider} response: partial usage, billing unresolved'
    tracker.add_usage(usage, Cost(provenance=unresolved), complete=False)


def anthropic_message(
    client: Any, tracker: BudgetTracker, prices: TokenPrices | None, **request: Any
) -> dict[str, Any]:
    """Stream one Anthropic response; return it whole, or what arrived of it marked incomplete.

    Every event is consumed and only a received message_stop completes a response. An
    unfinished one is never acted on (see :func:`anthropic_incomplete`): the usage it
    reported is kept, its billing unresolved, and it comes back as the partial message
    (empty if none started) with ``status`` ``incomplete`` and the reason in
    ``incomplete_details``, as OpenAI marks its own, with the text of what ended the
    stream as ``detail``. A message that didn't stop for tool use also carries
    ``input_json``: each tool call's input exactly as it streamed, by content index, since
    the SDK's parse of an unfinished one drops what doesn't parse. An emoji that the stream cut
    in two is one again, also in the model's signed thinking, which may only go back as it was
    signed (see :func:`~deepgym.json_reading.whole_json`).

    Args:
        client: The Anthropic client.
        tracker: The episode's accounting.
        prices: Caller rates, if any.
        **request: ``messages.stream`` keyword arguments.

    Raises:
        anthropic.APIError: If the request itself fails.
    """
    with client.messages.stream(**request) as stream:
        stopped = False
        failure: Exception | None = None
        fragments: dict[str, str] = {}
        try:
            for event in stream:
                stopped = stopped or event.type == 'message_stop'
                if event.type == 'content_block_delta' and event.delta.type == 'input_json_delta':
                    index = str(event.index)
                    fragments[index] = fragments.get(index, '') + event.delta.partial_json
        # Anything raised while reading (httpx or httpx2 transport errors, by SDK
        # version, or an error event) ends this response.
        except Exception as exc:  # noqa: BLE001
            failure = exc
        snapshot = _snapshot(stream)
    message = snapshot.model_dump(exclude_none=True) if snapshot is not None else {}
    if fragments and message.get('stop_reason') != 'tool_use':
        message['input_json'] = fragments
    if failure is not None or not stopped or snapshot is None:
        unresolved_usage(tracker, message.get('usage'), 'anthropic')
        # A stream that just ended was cut on the way; one that failed is the provider's
        # failure only if it tells (a delta the SDK can't parse is the model's output).
        details = {'reason': 'Response stream ended before completion', 'provider': True}
        if failure is not None:
            # Its text too: the SDK's error for a delta it can't parse quotes that delta,
            # which never reaches the snapshot or the fragments above.
            details = {
                'reason': f'Response stream failed: {type(failure).__name__}',
                'detail': str(failure),
                'provider': broke_the_stream(failure),
            }
        message |= {'status': 'incomplete', 'incomplete_details': details}
    return whole_json(message)


def anthropic_incomplete(message: dict[str, Any]) -> tuple[TerminationReason, str] | None:
    """How and why :func:`anthropic_message` returned *message* incomplete, or None if it
    completed: ``provider_error`` when the provider or network cut it, else ``error``."""
    if message.get('status') != 'incomplete':
        return None
    details = message['incomplete_details']
    return 'provider_error' if details['provider'] else 'error', details['reason']


OUTPUT_BLOCKED = 'Output blocked by content filtering policy'
"""Anthropic's words for output of the model's that its content filter held back. They come as the
error of any bad request, in a stream or as an HTTP 400."""


def has_output(response: Mapping[str, Any]) -> bool:
    """Whether *response*, whole or not, holds output of the model's, or its filter held it back."""
    held_back = OUTPUT_BLOCKED in str(response.get('incomplete_details'))
    return held_back or bool(response.get('content') or response.get('output'))


def stream_cut(response: dict[str, Any]) -> bool:
    """Tell whether *response* is what arrived of a stream cut before its response finished.

    Args:
        response: A provider's response, or what arrived of one, marked as
            :func:`anthropic_message` marks a stream that was cut.

    Returns:
        True if it is marked as a cut stream, so the usage it reports is partial. False for
        a response OpenAI ended ``incomplete`` itself, at its output limit or a content
        filter: that one finished, its ``incomplete_details`` name no ``provider`` and its
        usage is whole.
    """
    details = response.get('incomplete_details')
    return (
        response.get('status') == 'incomplete'
        and isinstance(details, dict)
        and 'provider' in details
    )


_ANTHROPIC_STOPS: dict[str | None, TerminationReason] = {
    'end_turn': 'completed',
    'stop_sequence': 'completed',
    'max_tokens': 'token_limit',
    'model_context_window_exceeded': 'token_limit',
    'refusal': 'refusal',
}
_ANTHROPIC_CONTINUES = frozenset({'max_tokens', 'pause_turn'})  # no tool call: asked to go on


def anthropic_stop(stop: str | None) -> TerminationReason:
    """Return how a complete Anthropic reply that stopped for *stop* ended.

    Args:
        stop: The reply's ``stop_reason``.

    Returns:
        ``completed`` if it ended on its own, ``refusal``, ``token_limit`` if the provider
        ended it at a token limit (the request's output maximum or the model's context
        window), and ``error`` for any other stop.
    """
    return _ANTHROPIC_STOPS.get(stop, 'error')


def anthropic_ended(message: dict[str, Any]) -> tuple[TerminationReason, str | None] | None:
    """How a complete *message* cuts the run short, with the error if it is one, or None if
    it does not.

    A refusal ends it. Tool calls are whole only if the message stopped for tool use: after
    any other stop one of them may hold input parsed from a fragment, so none runs. Without
    tool calls, a reply that stopped at ``max_tokens`` or paused is asked to continue, and
    what follows one that ended on its own is the agent's choice (the tool agents answer
    it, the computer agents finish); any other stop leaves nothing to continue from.
    Such an end is ``token_limit`` when the stop was a token limit (see
    :func:`anthropic_stop`), else ``error``.
    """
    stop = message.get('stop_reason')
    reason = anthropic_stop(stop)
    if reason == 'refusal':
        return reason, None
    if any(part['type'] == 'tool_use' for part in message['content']):
        if stop == 'tool_use':
            return None
        error = f'Response stopped ({stop}) before its tool calls were complete'
    elif stop in _ANTHROPIC_CONTINUES or reason == 'completed':
        return None
    else:
        error = f'Response did not complete: {stop or "no stop reason"}'
    return reason if reason == 'token_limit' else 'error', error


OWN_STOPS: frozenset[TerminationReason] = frozenset({'error', 'token_limit'})
"""What :func:`openai_incomplete` calls a response that stopped on its own account, as
against the provider's failure or block (``provider_error``, ``safety_check``)."""


def openai_incomplete(
    response: dict[str, Any], *, answered: bool = False
) -> tuple[TerminationReason, str] | None:
    """How and why an OpenAI response did not complete, or None if it did.

    Never act on, or blindly continue, a partial response; keep its reason. One
    ``incomplete`` at the model's output maximum is a bound the run hit
    (``token_limit``); one ``incomplete`` for any other reason (a content filter, say) is
    the policy's (``error``). Any other status (failed, cancelled) is the provider's
    (``provider_error``). A response that carries an ``error`` has its code and message
    in the reason: they tell an outage, which is worth a retry, from a content block.

    A failed response the provider's safety system blocked (:data:`SAFETY_BLOCK_CODES`)
    ends as :func:`~deepgym.agents.base.safety_block` says. The first model output counts in
    an earlier reply of the run and among the blocked response's own output items.

    Args:
        response: The provider's response.
        answered: Whether an earlier reply of this run completed, or the session had steps
            before it; for a single-turn reply, whether its own output had begun.
    """
    if response.get('status') == 'completed':
        return None
    details = response.get('incomplete_details') or {}
    reason = details.get('reason') or response.get('status')
    failure = response.get('error')
    parts = (
        (failure.get('code'), failure.get('message')) if isinstance(failure, dict) else (failure,)
    )
    named = ': '.join(str(part) for part in parts if part)
    why = f'Response did not complete: {reason}' + (f' ({named})' if named else '')
    if response.get('status') == 'incomplete':
        return 'token_limit' if reason == 'max_output_tokens' else 'error', why
    if isinstance(failure, dict) and failure.get('code') in SAFETY_BLOCK_CODES:
        return safety_block(why, answered=answered or bool(response.get('output')))
    return 'provider_error', why


def openai_blocked(exc: BaseException | None) -> bool:
    """Whether *exc* is the SDK's error for a request OpenAI's safety system blocked."""
    return getattr(exc, 'code', None) in SAFETY_BLOCK_CODES


def openai_failed(
    exc: Exception, tracker: BudgetTracker, *, summary: bool, answered: bool
) -> tuple[TerminationReason, str]:
    """How and why a run ends whose request to OpenAI failed with *exc*, not with a response.

    Args:
        exc: The SDK's error.
        tracker: The run's accounting, which knows whether its time ran out.
        summary: Whether the request asked for a reasoning summary (see
            :func:`summary_refused`).
        answered: Whether an earlier reply of this run completed, or the session had steps
            before it (see :func:`~deepgym.agents.base.safety_block`).
    """
    why = f'OpenAI {api_error(exc)}'
    if summary and summary_refused(exc):
        return 'setup_error', why
    reason = tracker.failure(exc)
    # The code decides, not the status: a 403 is not always about the account.
    if reason != 'time_budget' and openai_blocked(exc):
        return safety_block(why, answered=answered)
    return reason, why


def account(
    tracker: BudgetTracker,
    data: dict[str, Any] | None,
    prices: TokenPrices | None,
    provider: Literal['anthropic', 'openai'],
) -> None:
    """Add a response's usage and cost, then stop if a bound is spent.

    Raises:
        ValueError: If the provider returned no usage (billing is then unknown).
        BudgetExceeded: If time or spend is exhausted.
    """
    try:
        if not isinstance(data, dict):
            raise ValueError('provider did not return token usage')
        usage = _anthropic_usage(data) if provider == 'anthropic' else _openai_usage(data)
    except (KeyError, TypeError, ValueError):
        tracker.add_usage(None, Cost(provenance=f'{provider} usage unavailable; billing unknown'))
        raise
    tracker.add_usage(
        usage,
        prices.estimate(usage)
        if prices
        else Cost(
            provenance='provider token usage; prices not supplied',
        ),
    )
    tracker.check()


def validate_budget(budget: Budget, prices: TokenPrices | None) -> None:
    """Refuse a USD budget without explicit prices to measure it.

    Raises:
        ValueError: If *budget* has a USD limit and *prices* is None.
    """
    if budget.max_cost_usd is not None and prices is None:
        raise ValueError('A USD budget requires explicit TokenPrices with source provenance')


def response_usage(
    response: dict[str, Any], provider: Literal['anthropic', 'openai']
) -> Usage | None:
    """The usage a whole or partial provider *response* reports, or None when it reports
    none (or none that reads as usage)."""
    data = response.get('usage')
    if not isinstance(data, dict):
        return None
    with contextlib.suppress(KeyError, TypeError, ValueError):
        return _anthropic_usage(data) if provider == 'anthropic' else _openai_usage(data)
    return None


def _anthropic_usage(data: dict[str, Any]) -> Usage:
    return Usage(
        input_tokens=data['input_tokens'],
        output_tokens=data['output_tokens'],
        cache_read_tokens=data.get('cache_read_input_tokens') or 0,
        cache_write_tokens=data.get('cache_creation_input_tokens') or 0,
        reasoning_tokens=(data.get('output_tokens_details') or {}).get('thinking_tokens'),
    )


def _openai_usage(data: dict[str, Any]) -> Usage:
    details = data.get('input_tokens_details') or {}
    cached = details.get('cached_tokens') or 0
    written = details.get('cache_write_tokens') or 0
    return Usage(
        input_tokens=data['input_tokens'] - cached - written,
        output_tokens=data['output_tokens'],
        cache_read_tokens=cached,
        cache_write_tokens=written,
        reasoning_tokens=(data.get('output_tokens_details') or {}).get('reasoning_tokens'),
    )


def api_error(exc: Exception) -> str:
    """Describe a provider API error by class, status and the provider's own validation message.

    Only the structured error body is used, never the exception text, which may echo request
    content. Half a character in the message is U+FFFD, as a trace can't hold one.
    """
    status = getattr(exc, 'status_code', None)
    body = getattr(exc, 'body', None)
    error = body.get('error', body) if isinstance(body, dict) else None
    detail = error.get('message') if isinstance(error, dict) else None
    status_text = f' {status}' if status else ''
    detail_text = f': {detail}' if detail else ''
    return whole_text(f'{type(exc).__name__}{status_text}{detail_text}')
