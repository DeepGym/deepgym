"""What Claude Code 2.1.358 does while its model works in a gym's session, and a program of ours
that does it in its place. It starts the MCP server that it is told of, prints what the model says,
and asks for each call as soon as it is whole, so before the reply that makes it is over. The
commands in it are ours and harmless: a local session runs them on this machine."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple
from unittest.mock import patch

from deepgym import claude_code_session
from deepgym.agents.base import AgentResult, Budget, play_episode
from deepgym.claude_code_session import ClaudeCodeOutside
from deepgym.models import MultiTurnEnvironment, RunResult
from deepgym.own_claude_code import OwnClaudeCode
from deepgym.traces import Trace
from tests.agents.test_api import local_trace
from tests.agents.test_shell_tools import gym
from tests.claude_answers import MODEL, Event, failed, own_claude, reply, text
from tests.test_claude_code_reply import LOGIN

SCREENS = Budget(max_turns=None, max_seconds=None, stop_on_output_limit=True)
"""The budget of a screen."""
NUMBERS = {'id': 12345678901234567890, 'price': 1.0, 'change': -0.0}
"""None of these is the same once JavaScript has read and written it."""

_WORKS = """
import itertools, subprocess
((name, how),) = json.loads(sys.argv[sys.argv.index('--mcp-config') + 1])['mcpServers'].items()
server = subprocess.Popen([how['command'], *how['args']], stdin=-1, stdout=-1)
(here / f'server-{os.getpid()}').write_text(str(server.pid))
answers, asked, numbers = {}, {}, itertools.count()

def asks(number, method, **params):
    line = {'jsonrpc': '2.0', 'id': number, 'method': method, 'params': params}
    server.stdin.write(json.dumps(line).encode() + b'\\n')
    server.stdin.flush()

def told(number):
    while number not in answers:
        said = json.loads(server.stdout.readline())
        answers[said['id']] = said['result']
    return answers.pop(number)

def prints(**event):
    print(json.dumps(event), flush=True)

asks('hello', 'initialize', protocolVersion='2025-11-25', capabilities={}, clientInfo={})
told('hello')
asks('tools', 'tools/list')
tools = [f'mcp__{name}__{tool["name"]}' for tool in told('tools')['tools']]
servers = [{'name': name, 'status': 'connected'}]
for event in map(json.loads, (here / 'script.jsonl').read_text().splitlines()):
    match event:
        case {'type': 'starts', 'more': more}:
            about = {'mcp_servers': servers, 'claude_code_version': '2.1.358'}
            prints(type='system', subtype='init', tools=tools + more, **about)
        case {'type': 'asks', 'id': block, 'name': tool, 'input': given, **more}:
            ours = tool.removeprefix(f'mcp__{name}__')
            which = {'claudecode/toolUseId': more.get('block', block)}
            time.sleep(more.get('after_s', 0))
            asked.setdefault(block, []).append(number := next(numbers))
            asks(number, 'tools/call', name=ours, arguments=given, _meta=which)
            asks('ping', 'ping')
            told('ping')  # DeepGym takes one line after the other, so it has the call by now.
        case {'type': 'waits', 'for': blocks}:
            for block in blocks:
                result = told(asked[block].pop(0))
                error = {'is_error': True} if result['isError'] else {}
                came = {'type': 'tool_result', 'tool_use_id': block, 'content': result['content']}
                prints(type='user', message={'role': 'user', 'content': [came | error]})
        case _:
            prints(**event)
exec((here / 'last.py').read_text())
"""


def works(
    folder: Path,
    *script: Event,
    more: Sequence[str] = (),
    end: str = 'time.sleep(3600)',
) -> Path:
    """A ``claude`` in *folder* that follows this *script* in a session and then runs *end*. It has
    these *more* tools beside DeepGym's."""
    starts = {'type': 'starts', 'more': [*more]}
    lines = ''.join(f'{json.dumps(event)}\n' for event in (starts, *script))
    (folder / 'script.jsonl').write_text(lines)
    (folder / 'last.py').write_text(end)
    return own_claude(folder, [], _WORKS)


def bash(command: object, number: int = 1) -> Event:
    """The block of a reply that runs *command*, which is the call with this *number*."""
    return call('bash', {'command': command}, number)


def call(tool: str, given: object, number: int = 1) -> Event:
    name = f'mcp__deepgym__{tool}'
    return {'type': 'tool_use', 'id': f'toolu_{number}', 'name': name, 'input': given}


def turn(*blocks: Event, stop: str | None = 'tool_use', words: Sequence[Event] = ()) -> list[Event]:
    """A reply that has these *blocks*, and what comes of its calls. It ends with *stop* or, without
    one, breaks off after them with these *words* of Claude Code's."""
    calls = [block for block in blocks if block['type'] == 'tool_use']
    events = []
    for event in reply(*blocks, stop=stop):
        match event['event']:
            case {'type': 'content_block_stop', 'index': index}:
                block = blocks[index]
                whole = {'type': 'assistant', 'message': {'content': [block]}}
                events += [whole, event, *([{**block, 'type': 'asks'}] if block in calls else [])]
            case _:
                events.append(event)
    waits = {'type': 'waits', 'for': [block['id'] for block in calls]}
    return [*events, *words, *([waits] if calls else [])]


def ends(said: str) -> list[Event]:
    """The last reply, which only *said* this, and the end of the run."""
    result = {'type': 'result', 'subtype': 'success', 'is_error': False, 'result': said}
    return [*turn(text(said), stop='end_turn'), result]


DONE = ends('It is there.')
LOST = failed('API Error: Connection closed mid-response', 'server_error')


class Played(NamedTuple):
    """A run in a session, and how it was graded."""

    done: AgentResult
    graded: RunResult
    trace: Trace

    @property
    def ran(self) -> list[tuple[str, str]]:
        """What each step of the session did, and what came of it."""
        return [(step.action.content, step.observation.content) for step in self.trace.steps]

    @property
    def said(self) -> list[tuple[str, str]]:
        """Each message on the record after the task: who said it, and what its text is."""
        return [(message.role, text_of(message.content)) for message in self.done.messages[2:]]


def text_of(content: str) -> str:
    """The text of a message: a reply of the model's, a result of a call, or a note."""
    try:
        parts = json.loads(content)['content']
    except ValueError:
        return content
    return parts if isinstance(parts, str) else ''.join(part.get('text', '') for part in parts)


def plays(
    folder: Path,
    *script: Event,
    env: MultiTurnEnvironment | None = None,
    budget: Budget = SCREENS,
    hangs_s: float = 60,
    **how: object,
) -> Played:
    """The run in *env* of a Claude Code that follows this *script* (see :func:`works`). Its trace
    is trace.jsonl in *folder*. After *hangs_s* without a word it hangs."""
    env = env or gym()
    claude = OwnClaudeCode(str(works(folder, *script, **how)), LOGIN)
    with (
        patch.object(claude_code_session, '_HANGS_S', hangs_s),
        local_trace(env, folder / 'trace.jsonl') as session,
    ):
        agent = ClaudeCodeOutside(claude, MODEL)
        done, graded = play_episode(session, agent, task=env.task, budget=budget)
    return Played(done, graded, session.trace)
