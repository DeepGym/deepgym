"""How a run of the host's own Claude Code in a gym's session ends: with a verdict on what its model
did, or without one where the model had no part in the end. A program of ours does what the real
Claude Code does (see claude_sessions.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from deepgym.agents.base import Budget
from deepgym.exceptions import (
    DeepGymError,
    LoginLimitError,
    SandboxError,
    SandboxUnreachableError,
)
from deepgym.models import MultiTurnEnvironment
from deepgym.session import Session
from deepgym.traces import load_trace
from tests.agents.test_shell_tools import gym
from tests.claude_answers import AT_LIMIT, STOP, Event, failed, limited, text
from tests.claude_sessions import DONE, LOST, SCREENS, bash, plays, text_of, turn
from tests.test_claude_code_reply import FILTERED


@pytest.mark.parametrize(
    ('stop', 'reason'), [('max_tokens', 'output_limit'), ('refusal', 'refusal')]
)
def test_a_reply_that_the_api_would_end_with_ends_the_run(
    stop: str, reason: str, tmp_path: Path
) -> None:
    """Claude Code would ask its model to go on, and would run the call."""
    played = plays(tmp_path, *turn(text('I say'), bash('echo never'), stop=stop), *DONE)

    assert (played.done.termination_reason, played.ran) == (reason, [])
    assert played.graded.score == 0.0


def test_an_answer_that_the_provider_blocks_ends_the_run_though_a_call_waits(
    tmp_path: Path,
) -> None:
    """Claude Code says that the reply is over only once it has the result of the call."""
    blocked = turn(bash('echo never'), stop=None, words=failed(FILTERED, 'unknown')[:1])

    played = plays(tmp_path, *(event for event in blocked if event != STOP))

    assert (played.done.termination_reason, played.ran) == ('error', [])
    assert played.done.error == f'Response stream failed: {FILTERED}'
    assert played.graded.score == 0.0


def test_a_provider_that_fails_in_the_middle_of_a_reply_is_no_miss_of_the_models(
    tmp_path: Path,
) -> None:
    words, result = failed('API Error: Internal server error', 'unknown')
    begun = [event for event in turn(text('I say'), stop=None) if event != STOP]

    played = plays(tmp_path, *turn(bash('echo one')), *begun, words, STOP, result)

    assert (played.done.termination_reason, played.graded.score) == ('provider_error', 0.0)
    assert (played.graded.error_type, played.graded.has_verdict) == ('provider_error', False)
    assert played.done.error == 'Claude Code: API Error: Internal server error'


@pytest.mark.parametrize(
    ('said', 'why', 'reason'),
    [
        ('API Error: Stream idle timeout - no chunks received', 'api_error', 'provider_error'),
        ("The model's tool call could not be parsed", 'malformed_tool_use_exhausted', 'error'),
    ],
    ids=['silent-stream', 'no-call-in-it'],
)
def test_only_a_request_that_failed_is_the_providers_fault(
    said: str, why: str, reason: str, tmp_path: Path
) -> None:
    played = plays(
        tmp_path,
        *turn(bash('echo one')),
        *turn(text('I say'), stop=None),
        *failed(said, 'unknown', why=why),
    )

    assert played.done.termination_reason == reason
    assert played.graded.has_verdict is (reason == 'error')


def test_what_failed_before_the_last_reply_is_not_why_it_ended(tmp_path: Path) -> None:
    last = {'type': 'result', 'subtype': 'error_during_execution', 'is_error': True}
    lost = turn(bash('echo one'), stop=None, words=LOST[:1])

    done = plays(tmp_path, *lost, *turn(text('I say'), stop='end_turn'), last).done

    assert (done.termination_reason, done.error) == ('error', 'Claude Code: error_during_execution')


@pytest.mark.parametrize(
    'script',
    [failed('It may not exist', 'model_not_found', 404), DONE[-1:]],
    ids=['no-such-model', 'nothing-asked'],
)
def test_without_any_reply_there_is_no_verdict(script: list[Event], tmp_path: Path) -> None:
    played = plays(tmp_path, *script)

    assert played.done.termination_reason == played.graded.error_type == 'setup_error'


@pytest.mark.parametrize(
    ('failure', 'reason'),
    [(SandboxUnreachableError('gone'), 'provider_error'), (SandboxError('odd'), 'error')],
    ids=['network', 'other'],
)
def test_a_step_that_fails_ends_the_run(
    failure: DeepGymError, reason: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fails(*_: object, **__: object) -> None:
        raise failure

    monkeypatch.setattr(Session, 'step', fails)

    done = plays(tmp_path, *turn(bash('echo one')), *DONE).done

    why = f'Session step failed: {type(failure).__name__}'
    assert (done.termination_reason, done.turns, done.error) == (reason, 1, why)


def test_a_login_at_its_limit_ends_the_run_with_all_of_it_on_record(tmp_path: Path) -> None:
    script = [limited(resetsAt=1798731540), *failed(AT_LIMIT, 'rate_limit', 429)]

    with pytest.raises(LoginLimitError, match='has reached its limit'):
        plays(tmp_path, *turn(bash('echo one')), *script)

    trace = load_trace(tmp_path / 'trace.jsonl')
    (result,) = trace.unattached_messages
    assert (len(trace.steps), text_of(result.content)) == (1, 'Exit code 0\none\n')


@pytest.mark.parametrize(
    ('script', 'reason'),
    [((), 'setup_error'), (turn(bash('echo one')), 'provider_error')],
    ids=['at-once', 'after-a-reply'],
)
def test_one_that_ends_without_a_word_says_so(
    script: list[Event], reason: str, tmp_path: Path
) -> None:
    played = plays(tmp_path, *script, end="sys.stderr.write('no space left\\n'); sys.exit(3)")

    assert played.done.termination_reason == played.graded.error_type == reason
    why = 'Claude Code: it ended with code 3 and no answer. It said: no space left'
    assert played.done.error == why


@pytest.mark.parametrize(
    ('more', 'last', 'why'),
    [
        (['Bash'], {}, "gives its model a tool that is not DeepGym's: Bash. "),
        (
            ['EndConversation'],
            {'permission_denials': [{'tool_name': 'mcp__deepgym__bash'}]},
            'did not let its model call mcp__deepgym__bash',
        ),
    ],
    ids=['another-tool', 'not-allowed'],
)
def test_a_run_with_other_tools_than_ours_does_not_count(
    more: list[str], last: dict, why: str, tmp_path: Path
) -> None:
    *said, result = DONE

    played = plays(tmp_path, *said, result | last, more=more)

    assert played.done.termination_reason == played.graded.error_type == 'setup_error'
    assert why in played.done.error
    assert played.done.cli_version == played.trace.provenance.agent.version == '2.1.358'


def test_one_that_hangs_is_ended(tmp_path: Path) -> None:
    """While a call waits it says so again and again, so that is no sign of life."""
    beats = "\nfor _ in range(200):\n    prints(type='tool_progress')\n    time.sleep(0.1)"

    played = plays(tmp_path, *turn(bash('echo one')), end=beats, hangs_s=1)

    assert played.done.termination_reason == played.graded.error_type == 'provider_error'
    assert 'nothing came from it for' in played.done.error


def test_a_long_command_is_no_hanging(tmp_path: Path) -> None:
    played = plays(tmp_path, *turn(bash('sleep 1.2; echo slept')), *DONE, hangs_s=1)

    assert (played.done.termination_reason, played.ran[0][1]) == ('completed', 'slept\n')


@pytest.mark.parametrize(
    ('env', 'budget', 'reason'),
    [
        (gym(max_steps=1), SCREENS, 'session_done'),
        (gym(), Budget(max_turns=1), 'turn_budget'),
    ],
    ids=['steps-of-the-gym', 'turns'],
)
def test_a_limit_ends_the_run_and_what_was_done_is_scored(
    env: MultiTurnEnvironment, budget: Budget, reason: str, tmp_path: Path
) -> None:
    played = plays(
        tmp_path,
        *turn(bash('mkdir -p out; echo hello > out/note.txt')),
        *turn(bash('echo never', 2)),
        env=env,
        budget=budget,
    )

    done = played.done
    assert (done.termination_reason, done.turns, len(played.ran)) == (reason, 1, 1)
    assert played.graded.score == 0.5


def test_arguments_that_no_trace_can_hold_are_the_models_miss(tmp_path: Path) -> None:
    played = plays(
        tmp_path, *turn(bash('echo one')), *turn(bash(json.loads('[' * 300 + ']' * 300), 2))
    )

    assert (played.done.termination_reason, len(played.ran)) == ('error', 1)
    assert played.done.error.startswith('Invalid reply: ')
