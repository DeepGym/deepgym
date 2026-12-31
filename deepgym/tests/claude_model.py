"""A model of ours for the real Claude Code to ask, on 127.0.0.1 behind a closed proxy. The login
that it asks with is made up."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager

from deepgym.factory.builder_credentials import HostCredential
from deepgym.factory.builder_path import cli_program
from deepgym.factory.stand_in_model import Answering, served
from deepgym.own_claude_code import OwnClaudeCode
from tests.claude_answers import THOUGHT, TOKEN, Event, reply, text
from tests.test_builder_reads_cli import _cli

Reply = tuple[int, dict[str, str], bytes]
"""What the model answers to a request: the status, the headers and the body."""
FILTERED = 'Output blocked by content filtering policy'
FILTER = {'type': 'error', 'error': {'type': 'invalid_request_error', 'message': FILTERED}}
"""The end of a reply that the provider's output filter stops."""


def sends(*blocks: Event, stop: str | None = 'end_turn', then: tuple[Event, ...] = ()) -> Reply:
    """The model's reply with these *blocks*. Without a *stop* it breaks off after them, or ends
    with *then*."""
    events = [event['event'] for event in reply(*blocks, stop=stop)]
    events = [*events[: None if stop else -1], *then]
    body = ''.join(f'event: {event["type"]}\ndata: {json.dumps(event)}\n\n' for event in events)
    return 200, {'content-type': 'text/event-stream'}, body.encode()


def says(said: str, stop: str | None = 'end_turn', *then: Event) -> Reply:
    """The model's answer, which *said* this after its thoughts."""
    return sends(THOUGHT, text(said), stop=stop, then=then)


def refuses(status: int, kind: str, said: str, headers: dict[str, str] | None = None) -> Reply:
    body = {'type': 'error', 'error': {'type': kind, 'message': said}}
    headers = {'content-type': 'application/json', **(headers or {})}
    return status, headers, json.dumps(body).encode()


AT_ITS_LIMIT = refuses(
    429,
    'rate_limit_error',
    "It would exceed your account's rate limit.",
    {
        'anthropic-ratelimit-unified-status': 'rejected',
        'anthropic-ratelimit-unified-reset': str(int(time.time()) + 3600),
        'anthropic-ratelimit-unified-representative-claim': 'five_hour',
    },
)
"""What a login gets that has reached its limit."""


@contextmanager
def asked_of(*replies: Reply) -> Iterator[tuple[OwnClaudeCode, list[Event]]]:
    """The real Claude Code before a model that gives these *replies* in turn, and all that the
    model is asked. After the last one each request gets another answer, whole, or the same
    refusal: Claude Code asks again after some, and may still get there before it is ended."""
    asked: list[Event] = []
    then = replies[-1] if replies[-1][0] != 200 else says('Another one.')

    class Model(Answering):
        def do_POST(self) -> None:  # noqa: N802
            asked.append(json.loads(self.rfile.read(int(self.headers['content-length']))))
            status, headers, body = dict(enumerate(replies, 1)).get(len(asked), then)
            self.send_response(status)
            for name, value in ({'connection': 'close'} | headers).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

    with served(Model) as (url, proxies, _):
        env = {'CLAUDE_CODE_OAUTH_TOKEN': TOKEN, 'ANTHROPIC_BASE_URL': url, **proxies}
        login = HostCredential(env, {}, frozenset({TOKEN}), '')
        yield OwnClaudeCode(cli_program('claude', _cli('claude')), login), asked
