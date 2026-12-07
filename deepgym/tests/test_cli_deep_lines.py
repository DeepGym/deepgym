"""A CLI line nested too deep to keep as an event still counts for the run's turns, cost and
first output, and every reader of it afterwards takes it as text."""

import base64
import json
import time

import pytest

from deepgym import cli_runtime
from deepgym.agents.base import Budget, BudgetTracker
from deepgym.agents.cli_events import CliEvents
from deepgym.cli_runtime import EVENT_NESTING, CliExecution
from deepgym.console.item_content import _output
from deepgym.json_reading import CUT, read_json_cut
from deepgym.models import Action
from deepgym.session import SandboxBackend
from tests.agents.test_cli import stream as fixture
from tests.test_cli_runtime import request
from tests.test_sandboxes import _USERS, FakeSandbox

MODEL = 'claude-opus-5-5'  # the model the refusal recording asked for


def _reply(levels: int) -> str:
    """A reply of the requested model whose tool input holds *levels* nested lists."""
    reply = {
        'type': 'assistant',
        'parent_tool_use_id': None,
        'message': {
            'id': 'deep-reply',
            'model': MODEL,
            'role': 'assistant',
            'usage': {'input_tokens': 10, 'output_tokens': 5},
            'content': [{'type': 'tool_use', 'id': 't1', 'name': 'Bash', 'input': {'c': 'LISTS'}}],
        },
    }
    return json.dumps(reply).replace('"LISTS"', '[' * levels + ']' * levels)


def _consumed(monkeypatch: pytest.MonkeyPatch, levels: int) -> tuple[CliEvents, CliExecution]:
    """Run the CLI on the recorded refusal with nothing before it but setup, after the reply."""
    recorded = [json.dumps(event) for event in fixture('claude/2.1.334/refusal/first')]
    lines = [*recorded[:2], _reply(levels), *recorded[2:-1]]  # no result: it resets usage
    packet = {
        'data': base64.b64encode('\n'.join([*lines, '']).encode()).decode(),
        'status': {'exit_code': 0, 'stop_reason': None},
        'started': True,
    }
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: packet)
    events = CliEvents('anthropic', BudgetTracker(Budget()), model=MODEL)
    execution = SandboxBackend(FakeSandbox(False, [_USERS])).run_cli(request(), events.consume)
    return events, execution


@pytest.mark.parametrize('levels', [EVENT_NESTING, 2000, 100_000])
def test_a_reply_too_deep_to_keep_counts_as_one_kept_would(
    monkeypatch: pytest.MonkeyPatch, levels: int
) -> None:
    """It is the first output, so the refusal after it is scored, not left without a
    verdict; and it is a turn whose usage counts toward the cost."""
    shallow, kept = _consumed(monkeypatch, 3)
    deep, cut = _consumed(monkeypatch, levels)

    assert deep.stop_reason == shallow.stop_reason == 'refusal'
    assert deep.tracker.turns == shallow.tracker.turns
    assert deep.tracker.usage == shallow.tracker.usage
    assert deep.tracker.usage.input_tokens >= 10
    assert len(cut.events) == len(kept.events) - 1
    assert _reply(levels) in cut.output


def test_the_cut_keeps_what_lies_above_the_bound() -> None:
    line = '{"a": 1, "b": [[[2]]], "c": "[{\\"]"}'
    assert read_json_cut(line, 2) == {'a': 1, 'b': [CUT], 'c': '[{"]'}
    assert read_json_cut(line, 4) == {'a': 1, 'b': [[[2]]], 'c': '[{"]'}


def test_a_line_cut_inside_a_string_is_refused_at_once() -> None:
    """A run's last line can stop inside a string (cut at the output limit, or killed). One
    of 1,000,000 characters full of escaped quotes is refused in linear time: it took time
    quadratic in its length, minutes for 80,000 characters, on the host's loop."""
    line = '{"a": "' + '\\"' * 500_000
    started = time.monotonic()

    with pytest.raises(ValueError):
        read_json_cut(line, EVENT_NESTING)

    assert time.monotonic() - started < 5


def test_the_console_shows_a_line_too_deep_to_keep_as_text() -> None:
    deep = '{"type": "assistant", "a": ' + '[' * 2000 + ']' * 2000 + '}'
    shallow = '{"type": "result", "usage": {"input_tokens": 1}, "result": "ok"}'

    shown = _output(f'{deep}\n{shallow}', Action(action_type='cli', content='claude -p task'))

    assert shown == f'{deep}\n{{"type": "result", "result": "ok"}}'
