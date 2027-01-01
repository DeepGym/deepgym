"""OpenAI's agents send only what is new and name the response before it, so the model's server has
to keep its responses. Not every server does: the tool agent sends all of the conversation there."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from deepgym.error_text import warn_once

if TYPE_CHECKING:
    from openai import APIStatusError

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


# OpenAI's words and its code, as gateways pass them on
_ITEM_LOST = re.compile(
    r'\bitem (with id \S+ not found|\S+ of type \S+ was provided without its required)\b'
    r'|\binvalid_encrypted_content\b',
    re.IGNORECASE,
)


class Conversation:
    """What each request of a run holds, from the *first* item on: only what is new, after the last
    response, or all of it, as it came.

    OpenAI's own server keeps its responses (*kept*). Any other one gets all, whatever it says of
    itself, as many keep nothing or only a part. One that refuses its own items gets the last
    response's name instead, like a gateway in front of several servers of OpenAI's.
    """

    def __init__(self, first: dict[str, Any], *, kept: bool) -> None:
        self.kept = kept
        self._items, self._new = [first], 0
        self._last: str | None = None

    def add(self, *items: dict[str, Any]) -> None:
        self._items += items

    def answered(self, response: Mapping[str, Any]) -> None:
        """Go on from *response*."""
        self._items += response['output']
        self._new, self._last = len(self._items), response['id']

    def ask(self, send: Callable[..., dict[str, Any]], *args: Any, **fixed: Any) -> dict[str, Any]:
        """The server's response to the next request, which *send* sends with *args* and *fixed*."""
        import openai

        items, last = (self._items[self._new :], self._last) if self.kept else (self._items, None)
        try:
            return send(*args, input=items, previous_response_id=last, **fixed)
        except openai.APIStatusError as exc:
            if self.kept or not self._item_lost(exc):
                raise
        self.kept = True
        return self.ask(send, *args, **fixed)

    def _item_lost(self, exc: APIStatusError) -> bool:
        """Whether OpenAI refused the request for an item that it does not know, can't read, or
        misses. Words that the conversation holds do not count: some servers quote it, and each
        quote of a quote adds backslashes."""
        said, held = (json.dumps(each).replace('\\', '') for each in (exc.body, self._items))
        words = _ITEM_LOST.search(said)
        return words is not None and words[0] not in held


_FEWER = (
    'The server of %s counted fewer input tokens for a request than for an earlier one of the same '
    'run. It may have lost or cut a part of the conversation, and the model may no longer see the '
    f'task. The scores stay as they are. What to do: {_WHAT_TO_DO}'
)


class InputCount:
    """The input tokens that the server counts for the requests of a run with *model*.

    Some servers say nothing if they keep no response, or if they cut a conversation to fit their
    context. A request holds all that an earlier one held, but for what the model had thought until
    then, so a lower count is a sign of it. It is no proof, as a server can count only what it had
    not read before: the run goes on, and is scored.
    """

    def __init__(self, model: str) -> None:
        self._model = model
        self._least = self._written = 0

    def compare(self, response: Mapping[str, Any]) -> None:
        """Warn, once for the model, if the count for *response* is lower. A 0 is no count."""
        usage = response['usage']
        if 0 < usage['input_tokens'] < self._least:
            warn_once(logger, _FEWER, self._model)
        self._least = max(self._least, usage['input_tokens'] - self._written)
        self._written += usage['output_tokens']
