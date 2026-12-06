"""Every kept copy of a Claude Code or Codex reply (the agent's result, the trace, a stored
episode) is redacted against everything the run printed: a line too deep to keep as an
event and a run that failed after its reply included, and values that overlap hidden whole.
Only the final verifier reads the plain reply."""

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
# is no object (read through its parse and as text).
NOT_EVENTS = {
    'text': f'API_KEY={VALUE}',
    'bearer-over-two-lines': f'Authorization: Bearer\n{VALUE}',
    'json-list-url': json.dumps([f'postgres://app:{VALUE}@db:5432/app']),
    'json-list-assignment': json.dumps([f'API_KEY={VALUE}']),
}
REPLIES = {
    'claude': (ClaudeCodeAgent, claude(SAID, subtype='success', result=SAID)),
    'codex': (CodexAgent, [{'type': 'item.completed', 'item': REPLY}, DONE]),
}
FAILING = {
    **RUNS,
    'claude-value-on-stderr': (ClaudeCodeAgent, [NOT_EVENTS['text'], *REPLIES['claude'][1]]),
    'codex-value-on-stderr': (CodexAgent, [NOT_EVENTS['text'], *REPLIES['codex'][1]]),
}


def _shown_by_a_tool(output: str, agent_type: type) -> dict:
    """An event of *agent_type*'s CLI for a tool that printed *output*."""
    if agent_type is ClaudeCodeAgent:
        return {'type': 'user', 'message': {'content': [{**PRINTED, 'content': output}]}}
    return {'type': 'item.completed', 'item': {**COMMAND, 'aggregated_output': output}}


def _replying(text: str, agent_type: type) -> list[dict]:
    """The events of a run of *agent_type*'s CLI whose reply is *text*."""
    if agent_type is ClaudeCodeAgent:
        return claude(text, subtype='success', result=text)
    return [{'type': 'item.completed', 'item': {**REPLY, 'text': text}}, DONE]


# A value found by its name that the reply then runs into, read with the spaces dropped: `is`
# and the token's first 16 characters (a tool's output or stderr), `xyzw` and its first 6
# (stderr), or `is` and the first 8 of VALUE, which only a line too deep to keep shows.
PLANTED = f'PASSWORD=is{TOKEN[:16]}'
TOLD = f'The token is {TOKEN}.'
OVERLAPS = {
    **{
        f'{name}-tool-output': (agent_type, [_shown_by_a_tool(PLANTED, agent_type)], TOLD)
        for name, agent_type in (('claude', ClaudeCodeAgent), ('codex', CodexAgent))
    },
    'claude-stderr': (ClaudeCodeAgent, [PLANTED], TOLD),
    'codex-stderr': (CodexAgent, [PLANTED], TOLD),
    'codex-stderr-before-the-token': (
        CodexAgent,
        [f'PASSWORD=xyzw{TOKEN[:6]}'],
        f'see xyzw {TOKEN} end',
    ),
    'codex-value-in-a-line-too-deep': (
        CodexAgent,
        [too_deep_to_keep({'type': 'item.completed', 'item': COMMAND}), f'PASSWORD=is{VALUE[:8]}'],
        SAID,
    ),
}
HIDDEN_WHOLE = {
    TOLD: 'The token [REDACTED].',
    f'see xyzw {TOKEN} end': 'see [REDACTED] end',
    SAID: f'{ANSWER.replace(TOKEN, MARK)} The key {MARK}.',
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


@pytest.mark.parametrize(('agent_type', 'before', 'said'), OVERLAPS.values(), ids=OVERLAPS)
def test_values_that_run_into_each_other_are_hidden_whole_in_every_copy(
    monkeypatch, tmp_path, agent_type, before, said
):
    stream = [*before, *_replying(said, agent_type)]

    result, grade, recorded, replies = graded(monkeypatch, tmp_path, keyed(agent_type), stream)

    assert replies == [said] and grade.score == 1.0
    shown = HIDDEN_WHOLE[said]
    assert result.final_text == shown and load_trace(tmp_path / 't.jsonl').final_reply == shown
    stored = (recorded, result.model_dump_json())  # the step's events and output included
    assert not [
        part for part in (TOKEN[-8:], VALUE[-8:], 'xyzw') for text in stored if part in text
    ]


@pytest.mark.parametrize(('agent_type', 'stream'), FAILING.values(), ids=FAILING)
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


def test_a_value_only_one_events_own_fields_show_is_never_stored(monkeypatch, tmp_path):
    # Read with a later event's part of the same field, `API_KEY=` and VALUE run into ` later`.
    parts = [{'type': 'text', 'text': 'API_KEY='}, {'type': 'text', 'text': VALUE}]
    later = [{'type': 'text', 'text': ' later'}]
    shown = [{**PRINTED, 'content': content} for content in (parts, later)]
    stream = [{'type': 'user', 'message': {'content': [part]}} for part in shown]

    result, grade, recorded, replies = graded(
        monkeypatch, tmp_path, keyed(ClaudeCodeAgent), [*stream, *_replying(SAID, ClaudeCodeAgent)]
    )

    assert replies == [SAID] and grade.score == 1.0
    assert result.final_text == SHOWN and VALUE not in recorded


AROUND_A_DEEP_LINE = {
    # One field of two kept events: the line between them has the same field.
    'field': (
        {'type': 'item.completed', 'item': {'id': 'i2', 'type': 'agent_message', 'text': 'zz'}},
        {'type': 'item.completed', 'item': {'id': 'i3', 'type': 'agent_message', 'text': OWN[10:]}},
    ),
    # Across the kept events' border, as the events kept are read as one stream.
    'border': (
        {'type': 'item.completed', 'item': {'id': 'i2', 'type': 'reasoning'}},
        {OWN[10:]: 1, 'type': 'note'},
    ),
}


@pytest.mark.parametrize(('between', 'second'), AROUND_A_DEEP_LINE.values(), ids=AROUND_A_DEEP_LINE)
def test_a_key_split_around_a_line_too_deep_to_keep_is_hidden_in_the_kept_events(
    monkeypatch, between, second
):
    first = {'type': 'item.completed', 'item': {**REPLY, 'id': 'i0', 'text': f'key {OWN[:10]}'}}
    prints(monkeypatch, [first, too_deep_to_keep(between), second])
    execution = SandboxBackend(FakeSandbox(False, [_USERS])).run_cli(
        request(env={'ANTHROPIC_API_KEY': OWN}), lambda event: None
    )

    assert execution.events[0]['item']['text'] == f'key {MARK}'
    assert OWN[10:] not in json.dumps(execution.events)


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
