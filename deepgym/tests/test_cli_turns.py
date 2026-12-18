"""Tests for reading a CLI run's turns from its recorded stream events (traces/cli_turns.py)."""

from pathlib import Path

from deepgym.console.schemas import TraceDetail
from deepgym.console.trace_views import trace_row
from deepgym.models import Action
from deepgym.traces import TraceSummary, load_trace, read_summary, write_trace
from deepgym.traces.cli_turns import CliTurn, cli_turns, trace_turns
from tests.test_scanners import _step, _trace

# What Claude Code prints around the model's turns: none of it is a turn.
CLAUDE_NOISE = [
    {'type': 'system', 'subtype': 'init', 'model': 'claude-x', 'tools': ['Bash', 'Read']},
    {'type': 'system', 'subtype': 'thinking_tokens', 'estimated_tokens': 12},
    {'type': 'system', 'subtype': 'task_started', 'task_id': 't1', 'description': 'Index'},
    {'type': 'system', 'subtype': 'task_notification', 'task_id': 't1', 'status': 'done'},
    {'type': 'system', 'subtype': 'api_retry', 'attempt': 1, 'error': 'server_error'},
    {'type': 'rate_limit_event', 'rate_limit_info': {'status': 'allowed'}},
    {'type': 'tool_progress', 'tool_use_id': 'call-1', 'elapsed_time_seconds': 3},
]


def _said(kind: str, field: str, text: str, model: str = 'claude-x') -> dict:
    block = {'type': kind, field: text}
    return {'type': 'assistant', 'message': {'id': 'm', 'model': model, 'content': [block]}}


def _call(call_id: str, name: str, tool_input: dict) -> dict:
    block = {'type': 'tool_use', 'id': call_id, 'name': name, 'input': tool_input}
    return {'type': 'assistant', 'message': {'id': 'm', 'model': 'claude-x', 'content': [block]}}


def _answer(call_id: str, content: object, *, error: bool = False) -> dict:
    block = {'type': 'tool_result', 'tool_use_id': call_id, 'content': content, 'is_error': error}
    return {'type': 'user', 'message': {'role': 'user', 'content': [block]}}


def _result(text: str) -> dict:
    return {'type': 'result', 'subtype': 'success', 'is_error': False, 'result': text}


CLAUDE_RUN = [
    CLAUDE_NOISE[0],
    _said('thinking', 'thinking', 'Check the plan first.'),
    *CLAUDE_NOISE[1:5],
    _said('text', 'text', 'I will read the plan.'),
    _call('call-1', 'Read', {'file_path': '/work/plan.json'}),
    CLAUDE_NOISE[6],
    _answer('call-1', [{'type': 'text', 'text': '{"rows": 3}'}]),
    _call('call-2', 'Bash', {'command': 'sqlite3 shop.db ".tables"'}),
    _answer('call-2', 'Error: no such file', error=True),
    CLAUDE_NOISE[5],
    _said('text', 'text', 'Backup taken, plan applied.'),
    _result('Backup taken, plan applied.'),
]


def _item(event: str, item_id: str, kind: str, **fields: object) -> dict:
    return {'type': event, 'item': {'id': item_id, 'type': kind, **fields}}


CODEX_RUN = [
    {'type': 'thread.started', 'thread_id': 'th'},
    {'type': 'turn.started'},
    {'type': 'error', 'message': 'Reconnecting... 1/5 (stream disconnected)'},
    _item('item.completed', 'i0', 'error', message='Falling back from WebSockets to HTTPS'),
    _item('item.completed', 'i1', 'reasoning', text='List the tables.'),
    _item('item.started', 'i2', 'command_execution', command='ls', status='in_progress'),
    _item(
        'item.completed',
        'i2',
        'command_execution',
        command='ls',
        aggregated_output='ls: cannot open',
        exit_code=2,
        status='failed',
    ),
    _item('item.started', 'i3', 'file_change', changes=[{'path': 'a.txt', 'kind': 'add'}]),
    _item(
        'item.completed',
        'i3',
        'file_change',
        changes=[{'path': 'a.txt', 'kind': 'add'}],
        status='completed',
    ),
    {'type': 'error', 'message': 'Reconnecting... 2/5 (stream disconnected)'},
    _item('item.completed', 'i4', 'agent_message', text='Done: wrote a.txt.'),
    {'type': 'turn.completed', 'usage': {'input_tokens': 10, 'output_tokens': 5}},
]


def test_claude_code_turns_in_order_without_its_bookkeeping() -> None:
    turns = cli_turns(CLAUDE_RUN)
    assert [(turn.kind, turn.tool or turn.text) for turn in turns] == [
        ('thought', 'Check the plan first.'),
        ('said', 'I will read the plan.'),
        ('call', 'Read'),
        ('call', 'Bash'),
        ('reply', 'Backup taken, plan applied.'),
    ]
    read, bash = turns[2], turns[3]
    assert read.input == {'file_path': '/work/plan.json'}
    assert (read.output, read.returned, read.failed) == ('{"rows": 3}', True, False)
    assert (bash.output, bash.returned, bash.failed) == ('Error: no such file', True, True)
    # A retry of a call the provider failed is no error of the run's.
    assert not any('server_error' in turn.model_dump_json() for turn in turns)
    assert [turn.failed for turn in turns] == [False, False, False, True, False]


def test_a_claude_code_bash_call_that_exited_non_zero_has_its_exit_code() -> None:
    # Claude Code's Bash starts what a command that exited non-zero answers with that line.
    calls = [
        ('Bash', 'Exit code 1', True),
        (
            'Bash',
            [{'type': 'text', 'text': 'Exit code 127\n/bin/bash: shopctl: command not found'}],
            True,
        ),
        # A failed call that names no exit code first: a timeout, a later line, another tool.
        ('Bash', 'Command timed out after 2m 0.0s', True),
        ('Bash', 'npm ERR! missing script: build\nExit code 1', True),
        ('Bash', 'Exit code 2 and more', True),
        ('WebFetch', 'Exit code 2', True),
        # An answer that is no error has no exit code, whatever it says.
        ('Bash', 'Exit code 1\nfrom the log', False),
    ]
    events = []
    for at, (tool, content, error) in enumerate(calls):
        events += [
            _call(f'c{at}', tool, {'command': 'make'}),
            _answer(f'c{at}', content, error=error),
        ]
    turns = cli_turns(events)
    assert [turn.exit_code for turn in turns] == [1, 127, None, None, None, None, None]
    assert [turn.failed for turn in turns] == [True] * 6 + [False]
    assert turns[1].output == 'Exit code 127\n/bin/bash: shopctl: command not found'


def test_claude_code_reply_of_its_own_when_no_message_said_it() -> None:
    turns = cli_turns([_said('text', 'text', 'Working on it.'), _result('All rows moved.')])
    assert [(turn.kind, turn.text) for turn in turns] == [
        ('said', 'Working on it.'),
        ('reply', 'All rows moved.'),
    ]


def test_only_the_last_end_of_a_run_gives_the_final_reply() -> None:
    # A run with background tasks ends, goes on when a task reports back, and ends again.
    events = [
        _said('text', 'text', 'Started the import.'),
        _result('Started the import.'),
        _call('c', 'Bash', {'command': 'wc -l rows.csv'}),
        _answer('c', '3 rows.csv'),
        _said('text', 'text', 'Imported 3 rows.'),
        _result('Imported 3 rows.'),
    ]
    assert [turn.kind for turn in cli_turns(events)] == ['said', 'call', 'reply']
    # A run that went on after its last end has no final reply; nor has one that ended on an error.
    assert [turn.kind for turn in cli_turns(events[:4])] == ['said', 'call']
    failed = {'type': 'result', 'subtype': 'success', 'is_error': True, 'result': 'API Error'}
    assert [turn.kind for turn in cli_turns([*events[:5], failed])] == ['said', 'call', 'said']
    codex = [
        *CODEX_RUN[:-1],
        {'type': 'turn.completed'},
        _item('item.completed', 'z', 'reasoning', text='Hm'),
    ]
    assert [turn.kind for turn in cli_turns(codex)][-2:] == ['said', 'thought']


def test_claude_code_leaves_out_its_own_notices_and_strays() -> None:
    events = [
        _said('text', 'text', 'API Error: 500', model='<synthetic>'),
        _said('text', 'text', '   '),
        _answer('no-such-call', 'stray'),
        {'type': 'user', 'message': {'content': [{'type': 'text', 'text': 'reminder'}]}},
        _call('c', 'Grep', {'pattern': 'x'}),
        _answer('c', [{'type': 'image', 'source': 'png'}]),
        {'type': 'result', 'subtype': 'error_during_execution', 'is_error': True, 'result': 'x'},
    ]
    assert cli_turns(events) == [
        CliTurn(
            kind='call',
            tool='Grep',
            input={'pattern': 'x'},
            output='{"type": "image", "source": "png"}',
            returned=True,
        )
    ]


def test_codex_turns_in_order_without_its_notices() -> None:
    turns = cli_turns(CODEX_RUN)
    assert [(turn.kind, turn.tool or turn.text) for turn in turns] == [
        ('thought', 'List the tables.'),
        ('call', 'command_execution'),
        ('call', 'file_change'),
        ('reply', 'Done: wrote a.txt.'),
    ]
    command, change = turns[1], turns[2]
    assert command.input == {'command': 'ls'}
    assert (command.output, command.exit_code, command.failed) == ('ls: cannot open', 2, True)
    assert change.input == {'changes': [{'path': 'a.txt', 'kind': 'add'}]}
    assert (change.output, change.returned, change.failed) == (None, True, False)
    assert [turn.failed for turn in turns] == [False, True, False, False]


# A command each CLI ran, as it printed it; console-ui/test/cli-turns.ts titles the same input.
CLAUDE_SCRIPT = {
    'command': (
        "cd /app; python3 -I - <<'EOF'\n"
        'import sqlite3\n'
        "con = sqlite3.connect('shop.db')\n"
        'for (name,) in con.execute("select name from sqlite_master where type = \'table\'"):\n'
        "    print(name, con.execute(f'select count(*) from {name}').fetchone()[0])\n"
        'EOF'
    ),
    'description': 'List the tables with their row counts',
}
CODEX_SCRIPT = (
    "/bin/bash -lc \"python3 - <<'PY'\n"
    'import json\n'
    'from pathlib import Path\n'
    '\n'
    "orders = json.loads(Path('orders.json').read_text())\n"
    'print(f\\"{len(orders)} orders\\")\n'
    'PY"'
)


def test_a_command_call_keeps_what_the_cli_printed() -> None:
    """The page titles a command from what its call was given, so a turn keeps Claude Code's
    description and Codex's shell wrapper, quotes and all, as each CLI printed them."""
    claude = cli_turns([_call('call-1', 'Bash', CLAUDE_SCRIPT), _answer('call-1', 'orders 3')])
    done = {'aggregated_output': '3 orders\n', 'exit_code': 0, 'status': 'completed'}
    codex = cli_turns(
        [_item('item.completed', 'i1', 'command_execution', command=CODEX_SCRIPT, **done)]
    )

    assert [turn.input for turn in (*claude, *codex)] == [CLAUDE_SCRIPT, {'command': CODEX_SCRIPT}]


def test_an_empty_run_has_no_turns() -> None:
    assert cli_turns([]) == []
    assert cli_turns(CLAUDE_NOISE) == []
    assert trace_turns([Action(action_type='cli', content='claude -p')]) == []


def test_a_run_that_ended_early_keeps_its_open_call_and_has_no_reply() -> None:
    claude = cli_turns([*CLAUDE_RUN[:10], _call('call-2', 'Bash', {'command': 'sleep 99'})])
    assert [turn.kind for turn in claude] == ['thought', 'said', 'call', 'call']
    assert (claude[-1].returned, claude[-1].output) == (False, None)
    codex = cli_turns([*CODEX_RUN[:6], _item('item.completed', 'i9', 'agent_message', text='Hm')])
    assert [turn.kind for turn in codex] == ['thought', 'call', 'said']
    assert (codex[1].returned, codex[1].failed) == (False, False)


def test_only_a_trace_of_cli_runs_has_turns() -> None:
    cli = Action(action_type='cli', content='claude -p', events=tuple(CLAUDE_RUN))
    assert trace_turns([]) is None
    assert trace_turns([cli, Action(action_type='bash', content='ls')]) is None
    assert len(trace_turns([cli, cli]) or []) == 10


def test_summary_detail_and_row_count_a_cli_run_by_its_turns(tmp_path: Path) -> None:
    cli = Action(action_type='cli', content='claude -p --verbose', events=tuple(CLAUDE_RUN))
    trace = _trace('cli1', _step(1, cli, 'done'))
    path = write_trace(trace, tmp_path / 'cli1.jsonl')
    summary = read_summary(path)
    assert summary == TraceSummary.of(load_trace(path))
    assert (summary.steps, summary.cli_turns) == (1, 5)
    assert trace_row(summary).steps == 5
    detail = TraceDetail(
        **trace_row(summary).model_dump(),
        trace_id='cli1',
        env_name=None,
        title='t',
        env_variant=None,
        sources=['file'],
        job=None,
        trace=trace,
        prior_grades=[],
        labels=[],
        episode_labels=[],
        unreadable=[],
        termination=None,
    )
    assert detail.model_dump()['cli_turns'] == [turn.model_dump() for turn in cli_turns(CLAUDE_RUN)]


def test_a_trace_with_other_steps_keeps_its_step_count(tmp_path: Path) -> None:
    bash = Action(action_type='bash', content='ls')
    cli = Action(action_type='cli', content='claude -p', events=tuple(CLAUDE_RUN))
    for number, steps in enumerate(([bash], [cli, bash], [bash, cli])):
        trace = _trace('plain', *(_step(index, action) for index, action in enumerate(steps, 1)))
        summary = read_summary(write_trace(trace, tmp_path / f'plain{number}.jsonl'))
        assert (summary.cli_turns, trace_row(summary).steps) == (None, len(steps))
