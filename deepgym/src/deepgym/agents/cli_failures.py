"""Whose failure a CLI agent's failed model call is, from what the CLI printed about it.

The provider's own failures, refused credentials and an account the provider turned down
(out of credit, over a spend limit) are never the policy's, whenever they come: the run
gets no verdict. So does, on the agent's first action, a request the provider's safety system
blocked before the model's first output, since the task itself set it off. Anything else is
scored.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import JsonValue

from deepgym.agents.base import (
    ACCOUNT_ERRORS,
    SPEND_LIMIT_WORDS,
    error_is_named,
    safety_block,
)
from deepgym.exceptions import is_provider_fault_status
from deepgym.json_reading import read_json

CallFailure = Literal['error', 'provider_error', 'setup_error', 'safety_check']
"""How a failed model call ends a CLI run (see :func:`failed_call`)."""

# What Claude Code names a call refused because the account is out of credit, in `error` of
# the message it writes itself about the failed call. The result that follows has the HTTP
# status and the provider's error type, which are those of any other bad request.
CLAUDE_BILLING = 'billing_error'
# All its names there for a request that failed. The other two, `max_output_tokens` and `unknown`,
# can also stand for the end of a reply.
CLAUDE_FAILED_REQUESTS = (
    CLAUDE_BILLING,
    'account_on_hold',
    'authentication_failed',
    'cloud_credential_error',
    'invalid_request',
    'model_not_found',
    'oauth_org_not_allowed',
    'overloaded',
    'rate_limit',
    'server_error',
)

_PROVIDER_CODES = frozenset(
    {
        'usageLimitExceeded',
        'rateLimitExceeded',
        'serverOverloaded',
        'internalServerError',
        'unauthorized',
    }
)
_PROVIDER_TRANSPORT_CODES = frozenset(
    {
        'httpConnectionFailed',
        'responseStreamConnectionFailed',
        'responseStreamDisconnected',
        'responseTooManyFailedAttempts',
    }
)

# `codex exec --json` gives a failed turn a message and nothing else. These are the two ways
# the pinned release words the HTTP status of a failed model call (protocol/src/error.rs).
_CODEX_HTTP_STATUS = re.compile(
    r'(?:unexpected status|exceeded retry limit, last status:) (\d{3})\b'
)
# Failures it gives a sentence of its own in place of the status they came with
# (codex-api/src/api_bridge.rs): an HTTP 500, a 503 or 429 whose code says which capacity is
# missing, a rate limit the provider sends as a 503 or inside a stream, and a 403 with a page of
# Cloudflare's. The first has a typographic apostrophe. The last one came inside a stream: OpenAI's
# words for a server error, behind Codex's for any stream that ended early.
_CODEX_STATUS_SENTENCES = (
    ('We’re currently experiencing high demand, which may cause temporary errors.', 500),
    ('Selected model is at capacity. Please try a different model.', 503),
    ('Policy-restricted capacity is unavailable. ', 503),
    ('Flex capacity unavailable.', 429),
    ('rate limit exceeded: ', 429),
    ('Access blocked by Cloudflare. ', 403),
    (
        'stream disconnected before completion: '
        'An error occurred while processing your request. You can retry your request',
        500,
    ),
)

# Where a pinned CLI gives a refusal of the account no status, category or code, its words are
# all there is to read. Codex puts a sentence of its own in place of the codes it knows
# (protocol/src/error.rs), and `exec --json` drops the code: for an API key's account, for a
# ChatGPT plan that is used up, out of credits, at its spend cap or without Codex, and for a
# gateway's spend limit that came with no words. Claude Code prints a spend limit the
# account's owner set as an HTTP 400 like any other, with the provider's words.
_ACCOUNT_REFUSAL = re.compile(
    r'Quota exceeded\. Check your plan and billing details\.'
    r'|Your API (?:key|project|organization) has reached its spend limit\.'
    r'|You’ve hit your usage limit\b'
    r'|Your workspace is out of credits\.'
    r'|You hit your spend cap set (?:in|by the owner of) your workspace\.'
    r'|To use Codex with your ChatGPT plan, upgrade to Plus\b'
    r"|You've reached your spend limit\. Contact your administrator for more access\."
    rf'|API Error: 400 {SPEND_LIMIT_WORDS}'
)
# What Claude Code says, with no status, of an answer under an HTTP 200 that is none of the
# provider's, such as the page of a proxy or gateway. No reply of the model's makes it say so.
_CLAUDE_NO_ANSWER = 'API Error: API returned an empty or malformed response (HTTP '

# A safety block (deepgym.agents.providers.SAFETY_BLOCK_CODES) comes out with no status or code
# either: Codex prints the provider's words, of which only the first sentence stays the same, or
# a sentence of its own when the provider sent none (codex-api/src/api_bridge.rs). For a block of
# the agent's actions only the latter is known.
_SAFETY_BLOCKS = (
    'This content was flagged for possible cybersecurity risk.',
    'This request has been flagged for possible cybersecurity risk.',
    'This content was flagged for possible biological risk.',
    'This request has been flagged for possible biological risk.',
    'This request was blocked due to a misalignment policy violation.',
)

# Codex's words for a reply that ran into its output limit or a content filter.
CODEX_CUT_REPLY = re.compile(
    r'(?:stream disconnected before completion: )?Incomplete response returned, reason: '
)


def codex_error_reason(detail: dict[str, JsonValue]) -> Literal['error', 'provider_error']:
    """Classify the explicit provider codes; a message alone says nothing here."""
    code = detail.get('codexErrorInfo')
    if isinstance(code, str) and code in _PROVIDER_CODES:
        return 'provider_error'
    if isinstance(code, dict) and len(code) == 1:
        name, metadata = next(iter(code.items()))
        if name in _PROVIDER_TRANSPORT_CODES and isinstance(metadata, dict):
            status = metadata.get('httpStatusCode')
            if status is None or _provider_status(status):
                return 'provider_error'
    return 'error'


def codex_status(message: str) -> int | None:
    """Return the HTTP status of the failed model call that Codex's *message* for it names
    or stands for, or None when it tells none."""
    named = _CODEX_HTTP_STATUS.match(message)
    if named:
        return int(named[1])
    if _error_body(message) is not None:
        return 400
    return next(
        (status for words, status in _CODEX_STATUS_SENTENCES if message.startswith(words)), None
    )


def failed_call(
    message: str, status: JsonValue, *, answered: bool, out_of_credit: bool
) -> tuple[CallFailure, str]:
    """Name whose failure a model call is that ended in *message*, the CLI's words for it,
    and HTTP *status* (None when the CLI gave none). Return how it ends the run and its
    error, which ends with *message*.

    The provider's own failures, refused credentials and an account it turned down (out
    of credit, over a spend limit, or *out_of_credit* as the CLI said earlier) are never
    the policy's, whenever they come. A request the provider's safety system blocked is
    scored as it stands (``safety_check``) once the model's first output arrived
    (*answered*); before it the task itself set the block off, so it gets no verdict on the
    agent's first action (see :meth:`~deepgym.agents.cli_events.CliEvents.finish`) and
    its error starts with :data:`~deepgym.agents.base.TASK_TRIGGERS_SAFETY`. Any other
    failure before the model's first output is none of its doing (a bad model name or
    header, a stream that broke off). After it, the conversation the policy built may be
    the reason, or what it ran.
    """
    if out_of_credit or _provider_status(status) or _account_refused(message):
        return 'provider_error', message
    if message.startswith(_CLAUDE_NO_ANSWER):
        return 'provider_error', message
    if message.startswith(_SAFETY_BLOCKS):
        return safety_block(message, answered=answered)
    return ('error' if answered else 'setup_error'), message


def _provider_status(status: JsonValue) -> bool:
    """Whether *status*, as a CLI printed it, is an HTTP status never the policy's doing."""
    return type(status) is int and is_provider_fault_status(status)


def _error_body(message: str) -> dict[str, JsonValue] | None:
    """Return the provider's error when *message* is an error body as the provider sent it,
    which is all Codex prints of an HTTP 400."""
    try:
        body = read_json(message)
    except ValueError:
        return None
    error = body.get('error') if isinstance(body, dict) else None
    return error if isinstance(error, dict) else None


def _account_refused(message: str) -> bool:
    """Whether *message*, a CLI's own words for a failed model call, says the provider
    refused the account: it is out of credit, or over a limit on what it may spend."""
    if _ACCOUNT_REFUSAL.match(message):
        return True
    error = _error_body(message)  # Codex prints the body of an HTTP 400 as it came
    return error is not None and error_is_named(error, ACCOUNT_ERRORS)
