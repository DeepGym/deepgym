"""OpenAI's agents send only what is new and name the response before it, so the model's server has
to keep its responses. Not every server does."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from typing import Any

from deepgym.error_text import warn_once

logger = logging.getLogger(__name__)

_WHAT_TO_DO = (
    'https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/agent-harnesses.md'
    '#servers-that-keep-no-responses'
)

RESPONSE_NOT_KEPT = (
    "The model's server did not keep its last response, which this request goes on from. What to "
    f'do: {_WHAT_TO_DO}'
)
"""Starts the error of a run whose server refused a request so (see :func:`response_not_kept`)."""

_NAMES_IT = re.compile(r'\bprevious_response_id\b|\bresponse with id \S+ not found', re.IGNORECASE)


def response_not_kept(exc: BaseException, said: str) -> bool:
    """Whether a request that goes on from a response was refused for it: the server has lost it, or
    keeps none, like a gateway without a database, or OpenAI for an organization with zero data
    retention. The harness names that response, not the policy, so a run that this ends, at whatever
    turn, has no verdict.

    A 404 is always about it, as the same address and model have just answered. Many servers tell it
    only in what they *said*. That does not count in a refusal whose ``param`` is in the ``input``:
    it may quote the policy.
    """
    param = str(getattr(exc, 'param', None))
    return (
        getattr(exc, 'status_code', None) == 404
        or param == 'previous_response_id'
        or getattr(exc, 'code', None) == 'previous_response_not_found'
        or ('input' not in param and _NAMES_IT.search(said) is not None)
    )


_FEWER = (
    'The server of %s counted fewer input tokens for a later request of a run than for the first '
    'one. It may not keep the conversation, and the model then no longer sees the task. The scores '
    f'stay as they are. What to do: {_WHAT_TO_DO}'
)


class FirstInput:
    """The input tokens that the server counted for the first request of a run with *model*.

    Some servers that keep no response refuse nothing: the model gets only what is new. Each request
    goes on from the first one, so a lower count is a sign of it. It is no proof, as a server can
    count only what it had not read before: the run goes on, and is scored.
    """

    def __init__(self, model: str) -> None:
        self._model = model
        self._tokens: int | None = None

    def compare(self, response: Mapping[str, Any]) -> None:
        """Warn, once for the model, if the count for *response* is lower. A 0 is no count."""
        tokens = response['usage']['input_tokens']
        if self._tokens is None:
            self._tokens = tokens
        elif 0 < tokens < self._tokens:
            warn_once(logger, _FEWER, self._model)
