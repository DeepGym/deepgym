"""Every kept copy of a Claude Code or Codex reply (the agent's result, the trace, a stored
episode) is redacted against everything the run printed: a line too deep to keep as an
event and a run that failed after its reply included. Only the final verifier reads the
plain reply."""

import contextlib
import json
import sqlite3

import pytest

from deepgym.agents import ClaudeCodeAgent, CodexAgent
from deepgym.cli_runtime import CliExecutionError
from deepgym.console import record_episode
from deepgym.redaction import MARK
from deepgym.session import SandboxBackend
from deepgym.traces import load_trace
from tests.agents.test_cli_reply import (
    ANSWER,
    OWN,
    TOKEN,
    USAGE,
    claude,
    graded,
    keyed,
    prints,
    too_deep_to_keep,
)
from tests.test_cli_runtime import request
from tests.test_sandboxes import _USERS, FakeSandbox

VALUE = 'Xk9mQ2vLp7RtZ8wq'  # found only by the name a tool printed before the reply
SAID = f'{ANSWER} The key is {VALUE}.'
SHOWN = f'{ANSWER.replace(TOKEN, MARK)} The key is {MARK}.'
PRINTED = {'type': 'tool_result', 'tool_use_id': 't1', 'content': f'API_KEY={VALUE}'}
COMMAND = {
    'id': 'i0',
    'type': 'command_execution',
    'command': 'cat .env',
    'aggregated_output': f'API_KEY={VALUE}\n',
}
REPLY = {'id': 'i1', 'type': 'agent_message', 'text': SAID}
DONE = {'type': 'turn.completed', 'usage': USAGE}
RUNS = {
    'claude': (
        ClaudeCodeAgent,
        [
            {'type': 'user', 'message': {'content': [PRINTED]}},
            *claude(SAID, subtype='success', result=SAID),
        ],
    ),
    'codex': (
        CodexAgent,
        [
            {'type': 'item.completed', 'item': COMMAND},
            {'type': 'item.completed', 'item': REPLY},
            DONE,
        ],
    ),
    'codex-reply-too-deep-to-keep': (
        CodexAgent,
        [
            {'type': 'item.completed', 'item': COMMAND},
            too_deep_to_keep({'type': 'item.completed', 'item': REPLY}),
            DONE,
        ],
    ),
}
# Lines the CLI prints that are no event: its stderr (merged into the output), or JSON that
# is no object (read as text: here the value is a URL's password).
NOT_EVENTS = {
    'text': f'API_KEY={VALUE}',
    'json-list': json.dumps([f'postgres://app:{VALUE}@db:5432/app']),
}
REPLIES = {
    'claude': (ClaudeCodeAgent, claude(SAID, subtype='success', result=SAID)),
    'codex': (CodexAgent, [{'type': 'item.completed', 'item': REPLY}, DONE]),
}


@pytest.mark.parametrize(('agent_type', 'stream'), RUNS.values(), ids=RUNS)
def test_a_value_found_by_its_name_elsewhere_in_the_run_is_graded_but_never_stored(
    monkeypatch, tmp_path, agent_type, stream
):
    result, grade, recorded, replies = graded(monkeypatch, tmp_path, keyed(agent_type), stream)
    record_episode(load_trace(tmp_path / 't.jsonl'), db_path=tmp_path / 'console.db')
    with sqlite3.connect(tmp_path / 'console.db') as db:
        (stored,) = db.execute('SELECT trace FROM episodes').fetchone()

    assert replies == [SAID] and grade.score == 1.0  # the verifier read the value
    assert result.final_text == SHOWN and load_trace(tmp_path / 't.jsonl').final_reply == SHOWN
    assert json.loads(stored)['final_reply'] == SHOWN
    assert not [text for text in (recorded, stored, result.model_dump_json()) if VALUE in text]


@pytest.mark.parametrize('line', NOT_EVENTS.values(), ids=NOT_EVENTS)
@pytest.mark.parametrize(('agent_type', 'reply'), REPLIES.values(), ids=REPLIES)
def test_a_value_found_in_a_line_that_is_no_event_is_graded_but_never_stored(
    monkeypatch, tmp_path, agent_type, reply, line
):
    result, grade, recorded, replies = graded(
        monkeypatch, tmp_path, keyed(agent_type), [line, *reply]
    )

    assert replies == [SAID] and grade.score == 1.0
    assert result.final_text == SHOWN and load_trace(tmp_path / 't.jsonl').final_reply == SHOWN
    assert VALUE not in recorded and VALUE not in result.model_dump_json()


def test_a_value_found_only_across_two_fields_of_an_event_is_never_stored(monkeypatch, tmp_path):
    # Only the two parts read as one show the config line; the reply, too deep to keep as an
    # event, is hidden by what the run's end learns from the events.
    parts = [{'type': 'text', 'text': 'API_KEY='}, {'type': 'text', 'text': VALUE}]
    shown = {'type': 'tool_result', 'tool_use_id': 't1', 'content': parts}
    reply = too_deep_to_keep(claude(SAID, subtype='error_max_turns')[0])
    ended = {'type': 'result', 'subtype': 'error_max_turns', 'usage': USAGE}
    stream = [{'type': 'user', 'message': {'content': [shown]}}, reply, ended]

    result, grade, recorded, replies = graded(monkeypatch, tmp_path, keyed(ClaudeCodeAgent), stream)

    assert replies == [SAID] and grade.score == 1.0
    assert result.final_text == SHOWN and load_trace(tmp_path / 't.jsonl').final_reply == SHOWN
    assert VALUE not in recorded and VALUE not in result.model_dump_json()


def test_a_value_only_the_output_shows_takes_nothing_from_what_the_events_hide(
    monkeypatch, tmp_path
):
    # The line too deep to keep shows VALUE; stderr shows `is` and VALUE's first characters.
    # Hidden in one pass, the shorter value would take `is` and leave the rest of VALUE bare.
    deep = too_deep_to_keep({'type': 'item.completed', 'item': COMMAND})
    stderr = f'PASSWORD=is{VALUE[:8]}'
    stream = [deep, stderr, {'type': 'item.completed', 'item': REPLY}, DONE]

    result, grade, _, replies = graded(monkeypatch, tmp_path, keyed(CodexAgent), stream)

    # The step's output keeps its own one-pass redaction, as on main: the known overlap gap.
    assert replies == [SAID] and grade.score == 1.0
    assert result.final_text == SHOWN and load_trace(tmp_path / 't.jsonl').final_reply == SHOWN


@pytest.mark.parametrize(('agent_type', 'stream'), RUNS.values(), ids=RUNS)
def test_a_run_that_fails_after_its_reply_keeps_the_reply_redacted(
    monkeypatch, tmp_path, agent_type, stream
):
    failed = {'error': 'The CLI could not be stopped'}  # the supervisor's, once the CLI ended

    result, _, recorded, replies = graded(
        monkeypatch, tmp_path, keyed(agent_type), stream, **failed
    )

    assert result.termination_reason != 'completed' and replies == []  # no verifier ran
    assert result.final_text == SHOWN and load_trace(tmp_path / 't.jsonl').final_reply == SHOWN
    assert VALUE not in recorded and VALUE not in result.model_dump_json()


@pytest.mark.parametrize(
    'ending', [{}, {'error': 'The CLI could not be stopped'}], ids=['completed', 'failed']
)
def test_a_key_split_over_an_event_and_a_line_too_deep_to_keep_is_hidden_in_both(
    monkeypatch, ending
):
    halves = [{'id': 'i0', 'type': 'agent_message', 'text': f'key {OWN[:10]}'}]
    halves.append({'id': 'i1', 'type': 'agent_message', 'text': f'{OWN[10:]} rest'})
    deep = too_deep_to_keep({'type': 'item.completed', 'item': halves[1]})
    prints(monkeypatch, [{'type': 'item.completed', 'item': halves[0]}, deep], **ending)
    handed: list[dict] = []  # the first is the event kept: these dicts are the stored ones

    with pytest.raises(CliExecutionError) if ending else contextlib.nullcontext():
        SandboxBackend(FakeSandbox(False, [_USERS])).run_cli(
            request(env={'ANTHROPIC_API_KEY': OWN}), handed.append
        )

    assert [event['item']['text'] for event in handed] == [f'key {MARK}', f'{MARK} rest']


def test_a_found_value_that_spells_a_key_of_the_reply_hides_the_whole_stored_copy(
    monkeypatch, tmp_path
):
    # Read with the others when the run ends, the reply's `completed`, `item` and `id` spell it.
    command = {**COMMAND, 'aggregated_output': 'API_KEY=completeditemid\n'}
    reply = {'type': 'item.completed', 'item': {**REPLY, 'text': ANSWER}}
    stream = [{'type': 'item.completed', 'item': command}, reply, DONE]

    result, grade, _, replies = graded(monkeypatch, tmp_path, keyed(CodexAgent), stream)

    assert replies == [ANSWER] and grade.score == 1.0
    assert result.final_text == MARK == load_trace(tmp_path / 't.jsonl').final_reply


def test_a_found_value_that_spells_an_event_type_breaks_no_reply(monkeypatch, tmp_path):
    # Each `assistant` the run stored is [REDACTED] then, the message's own type included.
    printed = {'type': 'tool_result', 'tool_use_id': 't1', 'content': 'API_KEY=assistant'}
    said = claude('The deploy token is', f'{TOKEN}.', subtype='error_max_turns')
    stream = [{'type': 'user', 'message': {'content': [printed]}}, *said]

    result, grade, _, replies = graded(monkeypatch, tmp_path, keyed(ClaudeCodeAgent), stream)

    assert replies == [f'The deploy token is\n{TOKEN}.'] and grade.score == 1.0
    assert result.final_text == f'The deploy token is\n{MARK}.'
