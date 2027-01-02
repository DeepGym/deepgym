"""A CLI that did its work, said so, and then failed, in ``deepgym screen``: the verifier's grade
counts. Any other end of the CLI's keeps its reason, whatever the verifier gives. The sandbox, the
CLI's output and the model API are stand-ins."""

from __future__ import annotations

import json
from collections.abc import Callable
from types import SimpleNamespace

import pytest
from pydantic import JsonValue

from deepgym import cli_runtime, screen_runner
from deepgym.models import Action
from deepgym.screen import policy_outcomes, screen_task
from deepgym.session import VerifierOutput
from deepgym.traces import Trace, load_trace
from tests.agents.test_cli import stream
from tests.agents.test_cli_relay_agent import _codex_provider, _session
from tests.agents.test_cli_reply import packet
from tests.test_screen_host_login import ENV, host  # noqa: F401

Printed = list[dict[str, JsonValue] | str]
_FULL_DISK = (
    'Error: Claude Code could not save all of the output sent to a file because the disk is full '
    '(ENOSPC). Free up space on that disk before the next run.'
)
_KINDS = {
    'claude-code': ('claude/2.1.352/stream', 'claude-opus-5-5', 'anthropic'),
    'codex': ('codex/0.180.0/stream', 'gpt-x', 'openai'),
}


@pytest.fixture
def screened(host: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> Callable:  # noqa: F811
    """Screens one attempt whose CLI prints something, then ends. Gives its row and its trace."""
    _codex_provider(host.home)

    def screen(
        kind: str,
        printed: Printed,
        exit_code: int,
        *,
        stop: str | None = None,
        score: float = 1.0,
        acted: bool = False,
    ) -> tuple[dict, Trace]:
        ended = packet(printed, {'exit_code': exit_code, 'stop_reason': stop})
        monkeypatch.setattr(cli_runtime, '_poll', lambda *_: ended)
        session = _session(host.sandbox)
        verdict = f'{{"score": {score}, "passed": {str(score == 1).lower()}}}'
        session._backend.verify = lambda *_, **__: VerifierOutput(0, verdict, '')
        if acted:
            bash, start = Action(action_type='bash', content='true'), session.start
            monkeypatch.setattr(session, 'start', lambda: (start(), session.step(bash))[0])
        monkeypatch.setattr(host.dg, 'session', lambda env: session)
        runner = screen_runner.make_runner(host.dg, kind, host_relay=True)
        row = screen_task('task', ENV, runner, model=_KINDS[kind][1], attempts=1)
        assert len(session.trajectory.steps) == 1 + acted
        (attempt,) = row['attempts']
        return row, load_trace(host.home / 'traces' / f'{attempt["trace_id"]}.jsonl')

    return screen


def _run(kind: str) -> list[dict[str, JsonValue]]:
    return stream(_KINDS[kind][0])


@pytest.mark.parametrize('exit_code', [1, -9])
@pytest.mark.parametrize('kind', _KINDS)
@pytest.mark.parametrize('score', [1.0, 0.0])
def test_after_its_own_good_end_the_verifiers_grade_counts(
    screened: Callable, kind: str, exit_code: int, score: float
) -> None:
    row, trace = screened(kind, [*_run(kind), _FULL_DISK], exit_code, score=score)

    (attempt,) = row['attempts']
    assert (attempt['score'], attempt['passed'], attempt['reason']) == (score, score == 1, None)
    assert (row['policy_failures'], row['pass_rate'], row['solved']) == ({}, score, score)
    assert policy_outcomes([row]) == {'policy_failures': {}, 'truncated': 0}
    # Whoever reads the run finds how the CLI ended, in its own words too.
    (step,) = trace.steps
    assert step.exit_code == step.observation.metadata['exit_code'] == exit_code
    assert step.observation.content.endswith(f'{_FULL_DISK}\n')
    assert trace.result.score == score and trace.error is None


def test_events_that_a_full_disk_cut_before_a_good_end_cost_nothing(screened: Callable) -> None:
    """Claude Code then exits with 1. The start of a cut event stands in the line of the next."""
    *before, last_answer, end = _run('claude-code')
    glued = '{"type":"system"' + json.dumps({'type': 'system', 'subtype': 'thinking_tokens'})
    row, trace = screened('claude-code', [*before, glued, last_answer, end, _FULL_DISK], 1)

    (attempt,) = row['attempts']
    assert (attempt['score'], attempt['reason'], row['policy_failures']) == (1.0, None, {})
    (step,) = trace.steps
    assert list(step.action.events) == [*before, last_answer, end]
    assert glued in step.observation.content.splitlines()


@pytest.mark.parametrize('kind', _KINDS)
def test_after_an_earlier_step_a_good_end_counts_too(screened: Callable, kind: str) -> None:
    row, _ = screened(kind, [*_run(kind), _FULL_DISK], 1, acted=True)
    (attempt,) = row['attempts']
    assert (attempt['score'], attempt['reason'], row['policy_failures']) == (1.0, None, {})


@pytest.mark.parametrize('kind', _KINDS)
def test_the_last_of_two_good_ends_counts(screened: Callable, kind: str) -> None:
    row, _ = screened(kind, [*_run(kind), *_run(kind), _FULL_DISK], 1)
    (attempt,) = row['attempts']
    assert (attempt['score'], attempt['reason'], row['policy_failures']) == (1.0, None, {})


def _another_model(kind: str) -> Printed:
    """After the model's first output another one answers, and ends well."""
    *before, end = _run(kind)
    if kind == 'codex':
        said = 'model rerouted: gpt-x -> gpt-y (ModelUnavailable)'
        item = {'id': 'notice', 'type': 'error', 'message': said}
        return [*before, {'type': 'item.completed', 'item': item}, end]
    reply = next(event for event in reversed(before) if event['type'] == 'assistant')
    other = reply | {'message': reply['message'] | {'id': 'other', 'model': 'claude-haiku-5-5'}}
    return [*before, other, end]


def _reports_an_error(kind: str) -> Printed:
    *before, end = _run(kind)
    if kind == 'codex':
        return [*before, {'type': 'turn.failed', 'error': {'message': 'it broke'}}]
    return [*before, end | {'is_error': True, 'result': 'it broke'}]


def _uncounted(event: dict[str, JsonValue]) -> dict[str, JsonValue]:
    return {key: value for key, value in event.items() if 'usage' not in key.lower()}


def _without_usage(kind: str) -> Printed:
    """An end that no token count comes with. Codex's has to have one, so it can't be read."""
    *before, end = _run(kind)
    for event in before:
        if event['type'] == 'assistant':
            event['message']['usage'] = None
    return [*before, _uncounted(end)]


def _goes_on(kind: str) -> Printed:
    """A good end, perhaps one that the agent printed, then more turns and no other end."""
    *before, end = _run(kind)
    return [*before, end, *before]


def _one_more(**types: str) -> Callable[[str], Printed]:
    """A good end, then a single event of a turn that has no end: the last one before of the
    type that *types* gives for the CLI."""

    def printed(kind: str) -> Printed:
        *before, end = _run(kind)
        wanted = types[kind.replace('-', '_')]
        found = (
            e for e in reversed(before) if wanted in (e['type'], e.get('item', {}).get('type'))
        )
        return [*before, end, next(found)]

    return printed


def _ends_well_after_an_error(kind: str) -> Printed:
    return [*_reports_an_error(kind), *_run(kind)]


@pytest.mark.parametrize('exit_code', [1, -9])
@pytest.mark.parametrize('kind', _KINDS)
@pytest.mark.parametrize(
    ('printed', 'details'),
    [
        pytest.param(lambda kind: _run(kind)[:-1], 'exited with code', id='no end'),
        pytest.param(_reports_an_error, 'it broke', id='an end that reports an error'),
        pytest.param(_goes_on, 'exited with code', id='more turns after a good end'),
        pytest.param(
            _one_more(claude_code='assistant', codex='agent_message'),
            'exited with code',
            id='one more reply after a good end',
        ),
        pytest.param(
            _one_more(claude_code='user', codex='command_execution'),
            'exited with code',
            id='a tool result after a good end',
        ),
        pytest.param(_ends_well_after_an_error, 'it broke', id='a good end after an error'),
    ],
)
def test_any_other_end_stays_an_error(
    screened: Callable, kind: str, exit_code: int, printed: Callable, details: str
) -> None:
    row, trace = screened(kind, printed(kind), exit_code)

    (attempt,) = row['attempts']
    assert (attempt['score'], attempt['reason']) == (0.0, 'error')
    assert (row['policy_failures'], row['pass_rate']) == ({'error': 1}, 0.0)
    assert details in attempt['details'] and attempt['details'] == trace.error


def test_an_error_codex_reports_after_a_good_end_stays_an_error(screened: Callable) -> None:
    late = {'type': 'error', 'message': 'stream disconnected'}
    (attempt,) = screened('codex', [*_run('codex'), late], 1)[0]['attempts']
    details = 'openai CLI exited with code 1'
    assert (attempt['score'], attempt['reason'], attempt['details']) == (0.0, 'error', details)


@pytest.mark.parametrize(
    ('kind', 'details'),
    [
        ('claude-code', 'anthropic CLI exited with code 1'),
        ('codex', 'Invalid openai CLI event: turn usage must be a JSON object'),
    ],
)
def test_a_good_end_without_token_usage_stays_an_error(
    screened: Callable, kind: str, details: str
) -> None:
    (attempt,) = screened(kind, _without_usage(kind), 1)[0]['attempts']
    assert (attempt['score'], attempt['reason'], attempt['details']) == (0.0, 'error', details)


def test_one_message_that_no_token_usage_covers_stays_an_error(screened: Callable) -> None:
    """The other messages have theirs, and the end gives no sum of them all."""
    *before, end = _run('claude-code')
    reply = next(event for event in before if event['type'] == 'assistant')
    other = reply | {'message': _uncounted(reply['message']) | {'id': 'uncounted'}}
    (attempt,) = screened('claude-code', [*before, other, _uncounted(end)], 1)[0]['attempts']
    details = 'anthropic CLI exited with code 1'
    assert (attempt['score'], attempt['reason'], attempt['details']) == (0.0, 'error', details)


@pytest.mark.parametrize(
    ('kind', 'score', 'reason', 'answered'),
    [
        ('claude-code', None, 'model_changed', 'claude-haiku-5-5'),
        ('codex', 0.0, 'error', 'gpt-y'),
    ],
)
def test_a_good_end_of_another_model_is_not_the_requested_ones(
    screened: Callable, kind: str, score: float | None, reason: str, answered: str
) -> None:
    row, trace = screened(kind, _another_model(kind), 1)
    (attempt,) = row['attempts']
    assert (attempt['score'], attempt['reason']) == (score, reason)
    assert f'{answered} answered' in trace.error


@pytest.mark.parametrize('kind', _KINDS)
def test_a_deadline_after_a_good_end_still_says_that_it_cut_the_run_off(
    screened: Callable, kind: str
) -> None:
    row, trace = screened(kind, _run(kind), -9, stop='time_budget')

    assert (row['attempts'][0]['truncated'], row['truncated']) == (True, 1)
    assert trace.steps[0].observation.metadata['stop_reason'] == 'time_budget'
