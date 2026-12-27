"""A CLI run's turns, read from the stream events its one step recorded (``Action.events``).

A CLI agent records its whole session as one step: the CLI's command line, with every event
the CLI printed nested under it. Its turns are what a reader follows instead, in order: each
message and each thought the model wrote, each tool call with what it was given and what came
back, and the final reply, last. Claude Code's ``stream-json`` events and Codex's ``exec
--json`` events are read; the two share no event type.

Everything else is the CLI's own bookkeeping and no turn: system events (the session's start,
hooks, task notifications, token estimates, API retries), rate limit events, tool progress,
Claude Code's notices worded as a message of its own, Codex's reconnect notices, and the Codex
items in :data:`CODEX_NO_TURNS`. The step keeps every event whole.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, JsonValue

from deepgym.models import Action

# What Claude Code names as the model of a message it wrote itself, such as an API error.
_SYNTHETIC_MODEL = '<synthetic>'
CODEX_NOTICES = frozenset({'error', 'hook_prompt', 'function_call_output'})
"""The Codex items that hold nothing of the model's: a notice of the CLI's own, a hook's text,
and a result that something else put into the conversation."""
CODEX_NO_TURNS = CODEX_NOTICES | {'tool_call', 'sub_agent_activity'}
"""The Codex items that are no turn: those, and the two that name what was done and nothing else,
neither what a tool was given nor what came back. Codex prints a ``tool_call`` around the
commands its code tool runs and beside a message the model sends with a tool, which have items
of their own, and for calls it printed nothing of before 0.178.0, such as a wait: so a run has
the same turns whichever release ran it."""
# A Codex item's fields that its turn holds apart from its input.
_CODEX_OWN = frozenset({'id', 'type', 'status', 'aggregated_output', 'exit_code'})
# The line Claude Code's Bash starts the answer of a command that exited non-zero with.
_BASH_EXIT = re.compile(r'Exit code (\d+)(?:\n|$)')


class CliTurn(BaseModel):
    """One turn of a CLI run."""

    model_config = ConfigDict(frozen=True)

    kind: Literal['said', 'thought', 'call', 'reply']
    """said: a message the model wrote; thought: its thinking; call: a tool call; reply: the
    run's final reply, its last turn."""

    text: str = ''
    """What the model said or thought; empty for a call."""

    tool: str | None = None
    """The tool a call called, as the CLI names it: a Claude Code tool (Bash, Read, Edit) or a
    Codex item type (command_execution, file_change)."""

    input: dict[str, JsonValue] | None = None
    """What a call was given, as recorded: a Claude Code tool's input, or a Codex item's
    fields but its id, type, status, output and exit code."""

    output: str | None = None
    """What came back from a call, whole; None when nothing did."""

    returned: bool = False
    """Whether the call came back: an answer arrived, or the item completed."""

    failed: bool = False
    """Whether the CLI said the call failed: a Claude Code tool error, or a Codex item's failed
    status (a command's, on a non-zero exit code)."""

    exit_code: int | None = None
    """A command's exit code: a Codex command's, or the one a failed Claude Code Bash call's
    answer starts with (``Exit code 1``); None for any other call."""


def _words(value: JsonValue) -> str | None:
    """*value* when it is text that says something, else None."""
    return value if isinstance(value, str) and value.strip() else None


def _blocks(message: JsonValue) -> list[dict[str, JsonValue]]:
    """The content blocks of a Claude Code message."""
    content = message.get('content') if isinstance(message, dict) else None
    if not isinstance(content, list):
        return []
    return [block for block in content if isinstance(block, dict)]


def _line(block: JsonValue) -> str:
    """A block of a Claude Code tool's answer as text: a text block's text, else its JSON."""
    text = block.get('text') if isinstance(block, dict) and block.get('type') == 'text' else None
    return text if isinstance(text, str) else json.dumps(block, ensure_ascii=False)


def _answer(content: JsonValue) -> str:
    """A Claude Code tool's answer as text: text as it is, a list of blocks a line each
    (:func:`_line`), anything else as JSON, so it stays visible."""
    if content is None or isinstance(content, str):
        return content or ''
    if isinstance(content, list):
        return '\n'.join(_line(block) for block in content)
    return json.dumps(content, ensure_ascii=False)


class _Reader:
    """The turns of a run so far, while its events are read one by one."""

    def __init__(self) -> None:
        self.turns: list[CliTurn] = []
        self._open: dict[str, int] = {}  # where each call or item is in turns, by id
        # Where the run last ended, as a count of turns, and the final reply it ended with. A
        # run with background tasks ends more than once: only an end no turn came after counts.
        self._end: tuple[int, str | None] | None = None

    def read(self, event: dict[str, JsonValue]) -> None:
        kind = event.get('type')
        message = event.get('message')
        if kind == 'assistant' and isinstance(message, dict):
            if message.get('model') != _SYNTHETIC_MODEL:  # else the CLI's own notice
                for block in _blocks(message):
                    self._claude_block(block)
        elif kind == 'user':
            for block in _blocks(message):
                if block.get('type') == 'tool_result':
                    self._answered(block)
        elif kind == 'result':  # Claude Code's end: an error's result is the error, no reply
            ok = event.get('subtype') == 'success' and event.get('is_error') is not True
            self._end = (len(self.turns), _words(event.get('result')) if ok else None)
        elif kind in ('item.started', 'item.updated', 'item.completed'):
            self._codex_item(event.get('item'), completed=kind == 'item.completed')
        elif kind == 'turn.completed':  # Codex's end: its last message is its reply
            last = self.turns[-1] if self.turns else None
            self._end = (len(self.turns), last.text if last and last.kind == 'said' else None)

    def finish(self) -> list[CliTurn]:
        """The turns, the final reply last: the last message when it said the reply, else a
        turn of its own. A run that went on after its last end, or ended on an error, has none."""
        at, text = self._end or (-1, None)
        if at != len(self.turns) or text is None:
            return self.turns
        last = self.turns[-1] if self.turns else None
        if last is not None and last.kind == 'said' and last.text.strip() == text.strip():
            self.turns[-1] = last.model_copy(update={'kind': 'reply'})
        else:
            self.turns.append(CliTurn(kind='reply', text=text))
        return self.turns

    def _add(self, turn: CliTurn, key: JsonValue = None) -> None:
        """Add *turn*, or put it in place of the turn added before under the same id *key*."""
        at = self._open.get(key) if isinstance(key, str) else None
        if at is not None:
            self.turns[at] = turn
            return
        if isinstance(key, str):
            self._open[key] = len(self.turns)
        self.turns.append(turn)

    def _claude_block(self, block: dict[str, JsonValue]) -> None:
        kind = block.get('type')
        if kind == 'text' and (text := _words(block.get('text'))):
            self._add(CliTurn(kind='said', text=text))
        elif kind == 'thinking' and (text := _words(block.get('thinking'))):
            self._add(CliTurn(kind='thought', text=text))
        elif kind == 'tool_use' and isinstance(name := block.get('name'), str):
            tool_input = block.get('input')
            given = tool_input if isinstance(tool_input, dict) else None
            self._add(CliTurn(kind='call', tool=name, input=given), block.get('id'))

    def _answered(self, block: dict[str, JsonValue]) -> None:
        """Join a Claude Code tool's answer to its call; one that answers no call is left out."""
        key = block.get('tool_use_id')
        at = self._open.get(key) if isinstance(key, str) else None
        if at is None or self.turns[at].kind != 'call':
            return
        answer = _answer(block.get('content'))
        failed = block.get('is_error') is True
        exited = _BASH_EXIT.match(answer) if failed and self.turns[at].tool == 'Bash' else None
        self.turns[at] = self.turns[at].model_copy(
            update={
                'output': answer,
                'returned': True,
                'failed': failed,
                'exit_code': int(exited[1]) if exited else None,
            }
        )

    def _codex_item(self, item: JsonValue, *, completed: bool) -> None:
        """Add a Codex item as its turn, or put its newer state in place of the older one."""
        if not isinstance(item, dict) or not isinstance(kind := item.get('type'), str):
            return
        if kind in ('agent_message', 'reasoning'):
            if text := _words(item.get('text')):
                self._add(CliTurn(kind='said' if kind == 'agent_message' else 'thought', text=text))
            return
        if kind in CODEX_NO_TURNS:
            return
        exit_code = item.get('exit_code')
        code = exit_code if isinstance(exit_code, int) and not isinstance(exit_code, bool) else None
        output = item.get('aggregated_output')
        turn = CliTurn(
            kind='call',
            tool=kind,
            input={key: value for key, value in item.items() if key not in _CODEX_OWN},
            output=output if isinstance(output, str) else None,
            returned=completed,
            failed=item.get('status') == 'failed',
            exit_code=code,
        )
        self._add(turn, item.get('id'))


def cli_turns(events: Sequence[dict[str, JsonValue]]) -> list[CliTurn]:
    """The turns a CLI run's *events* hold, in order (see the module's docstring).

    Args:
        events: The run's stream events as its step recorded them (``Action.events``).

    Returns:
        Its turns; none for a run with no message, thought or call.
    """
    reader = _Reader()
    for event in events:
        reader.read(event)
    return reader.finish()


def count_turns(events: Sequence[dict[str, JsonValue]]) -> int:
    """How many turns :func:`cli_turns` gives for *events*, without reading what the calls of
    a Claude Code run got back, most of its bytes: an answer joins its call and adds no turn."""
    return len(cli_turns([event for event in events if event.get('type') != 'user']))


def trace_turns(actions: Sequence[Action]) -> list[CliTurn] | None:
    """The turns of a trace whose every action is a CLI run, in order: what the console lists
    as its steps. None when there is no action, or one is not a CLI run.

    Args:
        actions: The trace's actions, one per step.
    """
    if not actions or any(action.action_type != 'cli' for action in actions):
        return None
    return [turn for action in actions for turn in cli_turns(action.events)]
