"""What Claude Code 2.1.358 prints when it gives one answer, or none, and a program of ours that
prints it in its place."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable, Iterator
from itertools import count
from pathlib import Path
from typing import Any

MODEL = 'claude-haiku-5-5'
TOKEN = 'sk-ant-oat01-' + 'A1b2C3d4E5' * 4
Event = dict[str, Any]
_NUMBERS = count(1)  # Claude Code takes two replies with the same number for one.

# Each run writes down what it was given, prints events.jsonl and then does what end.py says.
_PROGRAM = """#!{python}
import json, os, sys, time
from pathlib import Path
here = Path({folder!r})
given = {{'argv': sys.argv[1:], 'env': dict(os.environ), 'files': os.listdir(), 'pid': os.getpid()}}
given['prompt'] = sys.stdin.buffer.read().decode()
(part := here / f'part-{{os.getpid()}}').write_text(json.dumps(given))
part.rename(here / f'given-{{os.getpid()}}.json')  # A test may wait for it, so it comes whole.
sys.stdout.write((here / 'events.jsonl').read_text())
sys.stdout.flush()
exec((here / 'end.py').read_text())
"""


def own_claude(folder: Path, events: Iterable[Event], end: str = 'time.sleep(3600)') -> Path:
    """A ``claude`` in *folder* that prints *events* and then runs *end*: left alone, it goes on
    asking its model for an hour, as Claude Code does after an answer that was cut off."""
    program = folder / 'claude'
    program.write_text(_PROGRAM.format(python=sys.executable, folder=str(folder)))
    program.chmod(0o755)
    (folder / 'events.jsonl').write_text(''.join(f'{json.dumps(event)}\n' for event in events))
    (folder / 'end.py').write_text(end)
    return program


def given(folder: Path) -> list[dict[str, Any]]:
    """What each run of the program in *folder* was given."""
    return [json.loads(path.read_text()) for path in sorted(folder.glob('given-*.json'))]


def _streamed(event: Event) -> Event:
    return {'type': 'stream_event', 'event': event, 'parent_tool_use_id': None}


STOP = _streamed({'type': 'message_stop'})
"""The end of a reply."""


def started() -> list[Event]:
    return [{'type': 'system', 'subtype': 'init', 'tools': [], 'claude_code_version': '2.1.358'}]


THOUGHT = {'type': 'thinking', 'thinking': 'Two times x.', 'signature': 'c2ln'}


def text(said: str) -> Event:
    return {'type': 'text', 'text': said}


def answer(said: str, stop: str | None = 'end_turn') -> list[Event]:
    """The events of an answer, which says this after its thoughts."""
    return reply(THOUGHT, text(said), stop=stop)


def reply(*blocks: Event, stop: str | None) -> list[Event]:
    """The events of a reply that has these *blocks*. Without a *stop* it broke off after them."""
    message = {
        **{'id': f'msg_{next(_NUMBERS)}', 'type': 'message', 'role': 'assistant'},
        **{'model': MODEL, 'content': []},
        **{'stop_reason': None, 'usage': {'input_tokens': 11, 'output_tokens': 1}},
    }
    events = [{'type': 'message_start', 'message': message}]
    for index, block in enumerate(blocks):
        events += ({**event, 'index': index} for event in _parts(block))
    if stop:
        ends = {'stop_reason': stop, 'stop_sequence': None}
        events.append({'type': 'message_delta', 'delta': ends, 'usage': {'output_tokens': 77}})
    return [*map(_streamed, events), STOP]


def _parts(block: Event) -> Iterator[Event]:
    """The events of a *block*, which starts empty and comes in halves. An input that is a string
    comes as it is: it may be no JSON at all."""
    said = {name: block[name] for name in ('thinking', 'text', 'signature') if name in block}
    empty = dict.fromkeys(said, '')
    if 'input' in block:
        given, empty = block['input'], {'input': {}}
        said = {'partial_json': given if isinstance(given, str) else json.dumps(given)}
    yield {'type': 'content_block_start', 'content_block': block | empty}
    for name, whole in said.items():
        kind = 'input_json_delta' if name == 'partial_json' else f'{name}_delta'
        for part in (whole[: len(whole) // 2], whole[len(whole) // 2 :]):
            yield {'type': 'content_block_delta', 'delta': {'type': kind, name: part}}
    yield {'type': 'content_block_stop'}


def failed(
    said: str, error: str, status: int | None = None, *, why: str = 'api_error'
) -> list[Event]:
    """The events of a request that failed for good: Claude Code's own words, and its result."""
    message = {'model': '<synthetic>', 'content': [{'type': 'text', 'text': said}]}
    words = {'type': 'assistant', 'message': message, 'error': error, 'api_error_status': status}
    result = {'type': 'result', 'subtype': 'success', 'is_error': True, 'result': said}
    return [words, result | {'terminal_reason': why}]


def limited(**limit: object) -> Event:
    """The event that tells of a refused request, with what it names of a *limit*."""
    return {'type': 'rate_limit_event', 'rate_limit_info': {'status': 'rejected', **limit}}


AT_LIMIT = "You've hit your 5-hour limit · resets 3:39pm (Europe/London)"
LOGIN_AT_LIMIT = [
    *started(),
    limited(resetsAt=1798731540, rateLimitType='five_hour', isUsingOverage=False),
    *failed(AT_LIMIT, 'rate_limit', 429),
]
"""All that comes from a login that has reached its limit."""
