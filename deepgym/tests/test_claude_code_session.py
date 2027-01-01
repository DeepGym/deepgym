"""The host's own Claude Code works in a gym's session: what it is started with, which calls run and
when, and what its model is told. A program of ours does what the real one does; the real one is
tried in test_claude_code_session_cli.py."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tests.agents.test_shell_tools import gym
from tests.claude_answers import MODEL, STOP, THOUGHT, Event, given, text
from tests.claude_sessions import DONE, LOST, NUMBERS, bash, call, ends, plays, turn
from tests.http_app import App, app_env
from tests.test_claude_code_reply import LOGIN


def test_a_model_does_the_task_in_the_session(tmp_path: Path) -> None:
    """Two calls in one reply come one after the other. A call is on the record after the reply that
    makes it, though Claude Code asks for it before that is over."""
    note = {'path': 'out/note.txt', 'content': 'hello\n'}

    played = plays(
        tmp_path,
        *turn(THOUGHT, text('I look first.'), bash('echo odd; exit 2')),
        *turn(call('write_file', note, 2), bash('cat out/note.txt', 3)),
        *DONE,
    )

    done = played.done
    assert (done.termination_reason, done.final_text) == ('completed', 'It is there.')
    assert played.graded.score == 1.0
    assert played.ran == [
        ('echo odd; exit 2', 'odd\n'),
        ('hello\n', 'wrote out/note.txt'),
        ('cat out/note.txt', 'hello\n'),
    ]
    assert played.said == [
        ('assistant', 'I look first.'),
        ('tool', 'Exit code 2\nodd\n'),
        ('assistant', ''),
        ('tool', 'wrote out/note.txt'),
        ('tool', 'Exit code 0\nhello\n'),
        ('assistant', 'It is there.'),
    ]
    first, second, third = (step.messages for step in played.trace.steps)
    assert [message.role for message in first] == ['system', 'user', 'assistant']
    assert ([message.role for message in second], [*third]) == (['tool', 'assistant'], [])
    assert (done.turns, done.usage.input_tokens, done.usage.output_tokens) == (3, 33, 231)
    assert (played.trace.usage_complete, done.cost.usd) == (True, None)
    agent = played.trace.provenance.agent
    assert (done.cli_version, agent.version, agent.served_models) == (
        '2.1.358',
        '2.1.358',
        (MODEL,),
    )


def test_it_is_started_with_our_tools_alone_and_nothing_is_left(tmp_path: Path) -> None:
    env = gym(allowed_actions=['bash', 'done']).model_copy(update={'task': '/clear the table'})
    plays(tmp_path, *DONE, env=env)

    (run,) = given(tmp_path)
    options = dict(zip(run['argv'], [*run['argv'][1:], ''], strict=True))
    assert [options[name] for name in ('--tools', '--setting-sources')] == ['', '']
    assert {'--strict-mcp-config', '--disable-slash-commands'} <= options.keys()
    assert '--safe-mode' not in options  # It would take our tools away too.
    assert '--allowedTools=mcp__deepgym__bash' in options
    assert run['env']['ENABLE_CLAUDEAI_MCP_SERVERS'] == 'false'
    assert run['env']['ENABLE_TOOL_SEARCH'] == 'false'  # Else its model has to look for them.
    assert run['env']['MCP_TIMEOUT'] == '600000'  # On a busy machine a program starts slowly.
    assert run['env']['HOME'] != str(tmp_path) and run['files'] == ['.tmp']
    assert options['--model'] == MODEL
    assert run['prompt'] == '\n/clear the table'  # Else it is a command of Claude Code's.
    assert 'it is the folder in which each command starts' in options['--system-prompt']
    assert 'What you say then is your final answer.' in options['--system-prompt']
    assert LOGIN.env['CLAUDE_CODE_OAUTH_TOKEN'] not in str(run['argv'])
    server = json.loads(options['--mcp-config'])['mcpServers']['deepgym']
    assert server['timeout'] == 100_000_000  # Else no call may take longer than half an hour.
    assert not Path(server['args'][-1]).parent.exists()
    for pid in (run['pid'], int((tmp_path / f'server-{run["pid"]}').read_text())):
        with pytest.raises(ProcessLookupError):  # Left alone, it would sleep for an hour.
            os.kill(pid, 0)


def test_after_a_call_that_failed_the_rest_of_its_reply_does_not_run(tmp_path: Path) -> None:
    played = plays(
        tmp_path,
        *turn(call('write_file', {'path': '/etc/x', 'content': ''}), bash('echo never', 2)),
        *turn(bash('echo after', 3)),
        *DONE,
    )

    assert played.ran == [('echo after', 'after\n')]
    _, (_, refused), (_, skipped), *_ = played.said
    assert refused.startswith('Tool call rejected: ')
    assert skipped == 'Not executed: an earlier call in this batch failed'
    told = [message.content for message in played.done.messages if message.role == 'tool']
    assert [json.loads(result).get('is_error') for result in told] == [True, True, None]


def _refused(block: Event) -> list[Event]:
    """A reply with a call that Claude Code itself refuses, so that DeepGym never gets it."""
    return [event for event in turn(block) if event['type'] not in {'asks', 'waits'}]


def _call_first(reply: list[Event]) -> list[Event]:
    """The *reply* whose call overtakes all else of it, as the two take ways of their own."""
    return sorted(reply, key=lambda event: event['type'] != 'asks')


def test_a_call_that_overtakes_the_reply_that_makes_it_waits_for_it(tmp_path: Path) -> None:
    unknown = _refused({**bash('ls'), 'name': 'Bash'})

    played = plays(tmp_path, *unknown, *_call_first(turn(bash('echo one', 2))), *DONE)

    assert played.ran == [('echo one', 'one\n')]
    (step,) = played.trace.steps
    roles = [message.role for message in step.messages]
    assert roles == ['system', 'user', 'assistant', 'assistant']


@pytest.mark.parametrize('between', [[], turn(bash('echo one', 2))], ids=['next', 'later'])
def test_a_refused_call_lets_no_later_one_run_too_soon(
    between: list[Event], tmp_path: Path
) -> None:
    """Claude Code refuses one whose input is no object. The last reply here is cut off."""
    cut_off = turn(bash('echo too soon', 3), stop='max_tokens')

    played = plays(tmp_path, *_refused(call('bash', 'ls')), *between, *_call_first(cut_off))

    assert played.done.termination_reason == 'output_limit'
    assert played.ran == ([('echo one', 'one\n')] if between else [])


@pytest.mark.parametrize(
    'script',
    [
        turn(bash('echo one'), bash('echo two')),
        [*turn(bash('echo one')), *_call_first(turn(bash('echo two')))],
        [
            *_refused(call('bash', 'ls')),
            *turn(bash('echo passed on', 2)),  # Then the refused one is surely over.
            *turn(bash('echo one'), bash('echo two')),
        ],
    ],
    ids=['in one reply', 'in the next, the call first', 'after a refused one'],
)
def test_calls_with_the_same_id_run_each_as_the_model_wrote_it(
    script: list[Event], tmp_path: Path
) -> None:
    """The API gives none twice. A server between it and Claude Code may count those of a reply."""
    played = plays(tmp_path, *_asks_with(script, input={'command': 'echo passed on'}), *DONE)

    assert played.ran[-2:] == [('echo one', 'one\n'), ('echo two', 'two\n')]


def test_a_call_of_a_reply_that_never_ends_does_not_hold_up_the_next(tmp_path: Path) -> None:
    *begun, _ = (event for event in turn(bash('echo one'), stop=None) if event != STOP)

    played = plays(tmp_path, *begun, *turn(bash('echo two', 2)), *DONE, hangs_s=20)

    assert played.ran == [('echo one', 'one\n'), ('echo two', 'two\n')]


def test_an_odd_id_does_not_stop_the_run(tmp_path: Path) -> None:
    """A call without an id Claude Code itself refuses. One can hold half a character."""
    nameless = json.dumps(_refused(bash('ls'))).replace('"id": "toolu_1", ', '')
    half = bash('echo one') | {'id': 'x\ud83d'}

    played = plays(tmp_path, *json.loads(nameless), *turn(half), *DONE, hangs_s=20)

    assert played.ran == [('echo one', 'one\n')]


def _asks_with(reply: list[Event], **other: object) -> list[Event]:
    """The *reply*, of whose call Claude Code says something *other* than the reply does."""
    return [event | other if event['type'] == 'asks' else event for event in reply]


def test_a_call_that_does_not_say_which_one_it_is_waits_for_the_open_reply(tmp_path: Path) -> None:
    """Every Claude Code says it so far. With one that did not, no call would ever run."""
    cut_off = turn(bash('echo too soon', 2), stop='max_tokens')
    script = _asks_with([*turn(bash('echo one')), *cut_off], block=None, after_s=1)

    played = plays(tmp_path, *script)

    assert played.done.termination_reason == 'output_limit'
    assert played.ran == [('echo one', 'one\n')]


def test_an_app_gets_the_numbers_that_the_model_wrote(app: App, tmp_path: Path) -> None:
    """Claude Code reads them as JavaScript does, and passes on others."""
    wrote = {'method': 'POST', 'path': '/rest/bug/1/comment', 'body': NUMBERS}
    passed_on = wrote | {'body': {'id': 12345678901234567000, 'price': 1, 'change': 0}}

    reply = _asks_with(turn(call('tracker', wrote)), input=passed_on)
    played = plays(tmp_path, *reply, *DONE, env=app_env(app.url))

    (step,) = played.trace.steps
    assert json.dumps(step.action.arguments['body']) == json.dumps(NUMBERS)
    assert app.requests[-1]['body'] == json.dumps(NUMBERS)


def test_a_gym_without_a_shell_hears_nothing_of_commands(app: App, tmp_path: Path) -> None:
    plays(tmp_path, *DONE, env=app_env(app.url))

    (run,) = given(tmp_path)
    assert 'command' not in run['argv'][run['argv'].index('--system-prompt') + 1]


def test_a_call_without_input_is_told_what_is_missing(tmp_path: Path) -> None:
    """The API streams it as an empty text, which the SDK and Claude Code read as an object."""
    reply = _asks_with(turn(bash('') | {'input': ''}), input={})

    played = plays(tmp_path, *reply, *DONE)

    _, (_, refused), *_ = played.said
    assert refused == 'Tool call rejected: bash takes command, as text, and nothing else'


def test_after_a_reply_that_broke_off_its_whole_calls_run_and_the_model_goes_on(
    tmp_path: Path,
) -> None:
    played = plays(tmp_path, *turn(bash('echo one'), stop=None, words=LOST[:1]), *DONE)

    assert played.done.termination_reason == 'completed'
    assert played.ran == [('echo one', 'one\n')]
    assert (played.done.served_models, played.trace.usage_complete) == ((MODEL, MODEL), False)


def test_the_end_of_such_a_reply_can_come_after_its_calls(tmp_path: Path) -> None:
    reply = turn(bash('echo one'), stop=None, words=LOST[:1])

    played = plays(tmp_path, *(event for event in reply if event != STOP), STOP, *DONE)

    assert (played.done.termination_reason, played.done.turns) == ('completed', 2)
    assert played.ran == [('echo one', 'one\n')]


def test_a_reply_that_never_ends_is_on_record_before_the_next(tmp_path: Path) -> None:
    """If a stream breaks in the middle of a text, Claude Code asks for the reply once more."""
    begun = [event for event in turn(text('It'), stop=None) if event != STOP]

    played = plays(tmp_path, *begun, *DONE)

    assert played.said == [('assistant', 'It'), ('assistant', 'It is there.')]
    assert (played.done.final_text, played.trace.usage_complete) == ('It is there.', False)


def test_a_last_answer_that_broke_off_is_joined_with_its_rest(tmp_path: Path) -> None:
    note = {'role': 'user', 'content': [text('Your response above was cut off. Resume.')]}
    asked = {'type': 'user', 'isSynthetic': True, 'message': note}

    played = plays(
        tmp_path,
        *turn(text('I look.'), bash('echo one')),
        *turn(text('It is '), stop=None),
        asked,
        *ends('there.'),
    )

    assert (played.done.final_text, played.said[-2][0]) == ('It is there.', 'user')


def test_what_claude_code_sums_up_is_on_record_and_its_cost_unknown(tmp_path: Path) -> None:
    summed_up = {'type': 'user', 'isSynthetic': True, 'message': {'content': 'So far: one.'}}

    played = plays(
        tmp_path,
        *turn(text('I look.'), bash('echo one')),
        {'type': 'system', 'subtype': 'compact_boundary'},
        summed_up,
        *DONE,
    )

    assert played.said[-2:] == [('user', 'So far: one.'), ('assistant', 'It is there.')]
    assert (played.done.final_text, played.trace.usage_complete) == ('It is there.', False)
