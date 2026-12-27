"""A Codex run has the same turns, commands and budget whichever release ran it.

From 0.178.0 on, ``codex exec --json`` prints items that name what was done and hold nothing
else: one around each command, one beside a message sent with a tool, one for each call that it
printed nothing of before. ``every-tool.jsonl`` is one scripted run on the release before and on
the pinned one, with a call of every tool the CLI offers: 9 turns, which the pinned release
prints as 26 items. The ``PROVENANCE.md`` beside each says how it was made.
"""

from __future__ import annotations

from typing import cast

import pytest
from pydantic import JsonValue

from deepgym.agents.base import AgentResult, Budget
from deepgym.agents.cli import CodexAgent
from deepgym.agents.versions import SUPPORTED_CLIS
from deepgym.models import Observation
from deepgym.session import Session
from deepgym.traces.cli_turns import CliTurn, cli_turns
from tests.agents.test_cli import PRICES, RecordingSession, parser

BEFORE, PINNED = 'codex/0.177.4', f'codex/{SUPPORTED_CLIS["openai"].version}'


def ran(recording: str, budget: Budget) -> tuple[AgentResult, list[CliTurn]]:
    """Replay *recording* as a CodexAgent run on *budget*: its result, and the turns a trace of
    it shows."""
    agent = CodexAgent(
        model='gpt-6.3-astra', api_key='secret-fixture', allow_model_credentials=True, prices=PRICES
    )
    result = agent.run(
        cast(Session, RecordingSession(recording)),
        Observation(content='', step=0),
        task='task',
        budget=budget,
    )
    ((_, action),) = result.trajectory.steps
    return result, cli_turns(action.events)


@pytest.mark.parametrize('recording', ['stream', 'every-tool'])
def test_a_run_reads_the_same_on_both_releases(recording: str) -> None:
    (before, turns), (now, shown) = (
        ran(f'{release}/{recording}', Budget()) for release in (BEFORE, PINNED)
    )
    assert shown == turns
    assert now.turns == before.turns == len(turns)
    held = {'termination_reason', 'final_text', 'usage', 'cost', 'error'}
    assert now.model_dump(include=held) == before.model_dump(include=held)
    assert now.termination_reason == 'completed'


def test_the_run_of_every_tool_shows_what_the_model_said_and_did() -> None:
    _, turns = ran(f'{PINNED}/every-tool', Budget())
    done = [
        (turn.kind, (turn.input or {}).get('command') or turn.tool or turn.text) for turn in turns
    ]
    assert done == [
        ('said', 'Half done.'),
        ('said', 'Which one?'),
        ('call', 'file_change'),
        ('call', "/usr/bin/bash -lc 'cat note.txt; exit 3'"),
        ('call', 'collab_tool_call'),
        ('call', 'collab_tool_call'),
        ('call', 'collab_tool_call'),
        ('call', "/usr/bin/bash -lc 'sleep 1; echo slept'"),
        ('reply', 'All tools called.'),
    ]


@pytest.mark.parametrize('max_turns', range(1, 11))
def test_max_turns_stops_a_run_at_the_same_turn_on_both_releases(max_turns: int) -> None:
    budget = Budget(max_turns=max_turns)
    (before, turns), (now, shown) = (
        ran(f'{release}/every-tool', budget) for release in (BEFORE, PINNED)
    )
    assert shown == turns
    assert now.turns == before.turns == min(max_turns, 9)
    ending = 'completed' if max_turns > 9 else 'turn_budget'
    assert now.termination_reason == before.termination_reason == ending


NAMES_A_CALL = [
    {'type': 'tool_call', 'tool': 'exec'},  # the code tool, around the commands it runs
    {'type': 'tool_call', 'tool': 'wait'},
    {'type': 'sub_agent_activity', 'kind': 'interacted'},
]
NOT_THE_MODELS = [
    {'type': 'error', 'message': 'Falling back from WebSockets.', 'severity': 'warning'},
    {'type': 'hook_prompt'},
    {'type': 'function_call_output', 'name': 'progress'},
]
BLOCKED: dict[str, JsonValue] = {
    'type': 'turn.failed',
    'error': {'message': 'This request has been flagged for possible cybersecurity risk.'},
}


def _name(item: dict[str, JsonValue]) -> str:
    return '-'.join(str(value) for value in item.values()).split()[0]


@pytest.mark.parametrize('item', [*NAMES_A_CALL, *NOT_THE_MODELS], ids=_name)
def test_an_item_that_holds_no_turn_is_neither_counted_nor_shown(
    item: dict[str, JsonValue],
) -> None:
    events = parser('openai', max_turns=1)
    printed = [
        {'type': kind, 'item': {'id': 'item_0', **item}}
        for kind in ('item.started', 'item.completed')
    ]
    assert [events.consume(event) for event in printed] == [None, None]
    assert (events.tracker.turns, cli_turns(printed)) == (0, [])


@pytest.mark.parametrize('kind', ['item.started', 'item.completed'])
@pytest.mark.parametrize(
    'item,reason',
    [
        *((item, 'safety_check') for item in NAMES_A_CALL),
        *((item, 'provider_error') for item in NOT_THE_MODELS),
    ],
    ids=lambda value: _name(value) if isinstance(value, dict) else value,
)
def test_only_an_item_of_the_models_own_decides_that_a_blocked_run_is_scored(
    item: dict[str, JsonValue], reason: str, kind: str
) -> None:
    """The provider's safety system blocks the next call. Once the model has done anything the
    run is scored as it stands; before that the task set the block off, and there is no verdict."""
    events = parser('openai')
    assert events.consume({'type': kind, 'item': {'id': 'item_0', **item}}) is None
    assert events.consume(BLOCKED) == reason
    assert events.finish(1, None, first_action=True) == reason


def test_a_stop_already_requested_outranks_a_safety_block() -> None:
    events = parser('openai', max_seconds=1e-100)
    assert events.consume({'type': 'turn.started'}) == 'time_budget'
    assert events.consume(BLOCKED) == 'time_budget'
    assert events.finish(-9, 'time_budget') == 'time_budget'
