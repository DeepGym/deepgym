"""What Claude Code 2.1.358 prints when it gives one answer, or none, and a program of ours that
prints it in its place."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

MODEL = 'claude-haiku-5-5'
TOKEN = 'sk-ant-oat01-' + 'A1b2C3d4E5' * 4
Event = dict[str, Any]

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


def started() -> list[Event]:
    return [{'type': 'system', 'subtype': 'init', 'tools': [], 'claude_code_version': '2.1.358'}]


def answer(text: str, stop: str | None = 'end_turn') -> list[Event]:
    """The events of an answer: its thoughts, then *text* in two parts. Without a *stop* it broke
    off there."""
    message = {
        **{'id': 'msg_1', 'type': 'message', 'role': 'assistant', 'model': MODEL, 'content': []},
        **{'stop_reason': None, 'usage': {'input_tokens': 11, 'output_tokens': 1}},
    }
    half = len(text) // 2
    events = [
        {'type': 'message_start', 'message': message},
        *_block(0, {'type': 'thinking'}, {'thinking': 'Two times x.'}, {'signature': 'c2ln'}),
        *_block(1, {'type': 'text'}, {'text': text[:half]}, {'text': text[half:]}),
    ]
    if stop:
        ends = {'stop_reason': stop, 'stop_sequence': None}
        events.append({'type': 'message_delta', 'delta': ends, 'usage': {'output_tokens': 77}})
    return [*map(_streamed, [*events, {'type': 'message_stop'}])]


def _block(index: int, kind: Event, *parts: dict[str, str]) -> list[Event]:
    """The events of the block *index*, which starts empty and comes in *parts*."""
    empty = kind | {name: '' for part in parts for name in part}
    deltas = [
        {'type': f'{name}_delta', name: said} for part in parts for name, said in part.items()
    ]
    return [
        {'type': 'content_block_start', 'index': index, 'content_block': empty},
        *({'type': 'content_block_delta', 'index': index, 'delta': delta} for delta in deltas),
        {'type': 'content_block_stop', 'index': index},
    ]


def failed(said: str, error: str, status: int | None = None) -> list[Event]:
    """The events of a request that failed for good: Claude Code's own words, and its result."""
    message = {'model': '<synthetic>', 'content': [{'type': 'text', 'text': said}]}
    words = {'type': 'assistant', 'message': message, 'error': error, 'api_error_status': status}
    return [words, {'type': 'result', 'subtype': 'success', 'is_error': True, 'result': said}]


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
