"""The real Claude Code works in a gym's session: its model gets DeepGym's tools and no others, each
call is one step, and each way to end is told apart. The model is ours (see claude_model.py).
Skipped without the CLI. Run with Claude Code 2.1.358 on macOS."""

from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType

import pytest

from deepgym import _mcp_pipe, own_claude_code
from deepgym.agents.base import play_episode
from deepgym.agents.tool_episode import tool_specs
from deepgym.claude_code_session import ClaudeCodeOutside
from deepgym.exceptions import LoginLimitError
from deepgym.models import MultiTurnEnvironment
from tests.agents.test_api import local_trace
from tests.agents.test_shell_tools import gym
from tests.claude_answers import MODEL, THOUGHT, Event, text
from tests.claude_model import AT_ITS_LIMIT, FILTER, FILTERED, Reply, asked_of, sends
from tests.claude_sessions import NUMBERS, SCREENS, Played, bash, call
from tests.http_app import BIG, App, app_env

pytestmark = pytest.mark.usefixtures('cli_host')
NOTE = {'path': 'out/note.txt', 'content': 'hello\n'}
DONE = sends(text('It is there.'))
WITH_READ = (*own_claude_code._ARGS, '--tools', 'Read')


def played(
    folder: Path, *replies: Reply, env: MultiTurnEnvironment | None = None
) -> tuple[Played, list[Event]]:
    """The run in *env* of the real Claude Code whose model gives these *replies*, and what the
    model was asked."""
    env = env or gym()
    with (
        asked_of(*replies) as (claude, asked),
        local_trace(env, folder / 'trace.jsonl') as session,
    ):
        agent = ClaudeCodeOutside(claude, MODEL)
        done, graded = play_episode(session, agent, task=env.task, budget=SCREENS)
    return Played(done, graded, session.trace), asked


def test_the_model_works_with_our_tools_and_gets_what_came_of_them(tmp_path: Path) -> None:
    look = bash('echo odd; exit 2')

    run, asked = played(
        tmp_path,
        sends(THOUGHT, text('I look first.'), look, stop='tool_use'),
        sends(call('write_file', NOTE, 2), bash('cat out/note.txt', 3), stop='tool_use'),
        DONE,
    )

    assert (run.done.termination_reason, run.done.final_text) == ('completed', 'It is there.')
    assert (run.graded.score, run.trace.usage_complete) == (1.0, True)
    assert run.ran == [
        ('echo odd; exit 2', 'odd\n'),
        ('hello\n', 'wrote out/note.txt'),
        ('cat out/note.txt', 'hello\n'),
    ]
    first, _, last = asked
    assert first['tools'] == [
        {'name': f'mcp__deepgym__{name}', 'description': does, 'input_schema': takes}
        for name, does, takes in tool_specs(gym())
        if name != 'done'
    ]
    assert (first['output_config']['effort'], first['max_tokens']) == ('max', 128000)
    assert run.done.messages[0].content in [part['text'] for part in first['system']]
    results = [
        [part for part in turn['content'] if part['type'] == 'tool_result']
        for turn in last['messages']
        if turn['role'] == 'user' and isinstance(turn['content'], list)
    ]
    told = [[part['content'] for part in turn] for turn in results if turn]
    assert [[*map(_said, turn)] for turn in told] == [
        ['Exit code 2\nodd\n'],
        ['wrote out/note.txt', 'Exit code 0\nhello\n'],
    ]


def _said(content: str | list[Event]) -> str:
    return content if isinstance(content, str) else ''.join(part['text'] for part in content)


def test_long_texts_of_an_app_reach_the_model_whole(app: App, tmp_path: Path) -> None:
    """By itself Claude Code would cut off what a tool does, and put a long reply of the app in a
    file on this machine, which no tool reads."""
    env, does = app_env(app.url), 'Reads and writes bugs.' * 500
    tools = [tool.model_copy(update={'description': does}) for tool in env.tools]
    look = call('tracker', {'method': 'GET', 'path': '/rest/bug/1'})

    run, asked = played(
        tmp_path,
        sends(look, stop='tool_use'),
        DONE,
        env=env.model_copy(update={'tools': tuple(tools)}),
    )

    assert run.done.termination_reason == 'completed'
    ((name, told),) = [(tool['name'], tool['description']) for tool in asked[0]['tools']]
    assert (name, told) == ('mcp__deepgym__tracker', does)
    assert BIG in json.dumps(asked[-1]['messages'])


def test_numbers_reach_an_app_as_the_model_wrote_them(app: App, tmp_path: Path) -> None:
    given = {'method': 'POST', 'path': '/rest/bug/1/comment', 'body': NUMBERS}

    played(tmp_path, sends(call('tracker', given), stop='tool_use'), DONE, env=app_env(app.url))

    assert app.requests[-1]['body'] == json.dumps(NUMBERS)


@pytest.mark.parametrize(
    ('reply', 'reason', 'ran'),
    [
        (sends(bash('echo one'), stop='max_tokens'), 'output_limit', 0),
        (sends(bash('echo one'), stop='refusal'), 'refusal', 0),
        (sends(bash('echo one'), stop=None, then=(FILTER,)), 'error', 0),
        (sends(bash('echo one'), stop=None), 'completed', 1),
        (sends(bash('echo one'), text('I'), stop=None), 'completed', 1),
    ],
    ids=['cut-off', 'refused', 'filtered', 'broke-off', 'broke-off-later'],
)
def test_a_reply_that_did_not_end_well_ends_the_run_as_with_the_api(
    reply: Reply, reason: str, ran: int, tmp_path: Path
) -> None:
    """One whose stream broke off is the exception: Claude Code runs the calls that are whole in it
    and goes on, and an API agent would have to begin again."""
    run, _ = played(tmp_path, reply, DONE)

    assert (run.done.termination_reason, len(run.ran)) == (reason, ran), run.done.error
    assert run.graded.has_verdict
    assert reason != 'error' or FILTERED in run.done.error


def test_a_login_that_reaches_its_limit_on_the_way_has_no_verdict(tmp_path: Path) -> None:
    with pytest.raises(LoginLimitError, match='You.ve hit'):
        played(tmp_path, sends(bash('echo one'), stop='tool_use'), AT_ITS_LIMIT)


@pytest.mark.parametrize(
    ('module', 'name', 'value', 'why'),
    [
        (_mcp_pipe, '__file__', '/nowhere/pipe.py', "behind DeepGym's tools: "),
        (own_claude_code, '_ARGS', WITH_READ, "not DeepGym's: Read. "),
    ],
    ids=['a-program-that-cannot-start', 'one-more-tool'],
)
def test_a_model_without_our_tools_alone_has_no_verdict(
    module: ModuleType,
    name: str,
    value: object,
    why: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(module, name, value)

    run, _ = played(tmp_path, DONE)

    assert (run.done.termination_reason, run.graded.has_verdict) == ('setup_error', False)
    assert why in run.done.error and run.done.cli_version
