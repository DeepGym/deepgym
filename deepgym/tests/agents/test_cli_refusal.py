"""A Claude Code run the model refused, replayed from recordings of the pinned release.

The recordings are in ``fixtures/claude/2.1.334/refusal``. ``PROVENANCE.md`` beside them
says how each was made and what it shows. All but ``fallback.jsonl`` were made with the
switch the runtime sets (``CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK``): with it, no recorded
refusal made the CLI ask another model.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import JsonValue

from deepgym.agents.base import Budget, BudgetTracker, play_episode
from deepgym.agents.cli import ClaudeCodeAgent
from deepgym.agents.cli_events import CliEvents
from deepgym.cli_runtime import CliExecution, CliRequest
from deepgym.models import MultiTurnEnvironment
from deepgym.screen import ScreenAttempt
from deepgym.session import Session
from deepgym.traces import AgentMeta, EnvFingerprint, Provenance, TracedSession, load_trace
from tests.agents.test_cli import SetupWriterBackend
from tests.agents.test_cli import stream as fixture

MODEL = 'claude-opus-5-5'  # the model every recording asked for
FLAG = 'Task triggers provider safety: '
# How the CLI words a refusal that ends the run.
ENDED = "API Error: Opus 5.5's safeguards flagged this "

Event = dict[str, JsonValue]


def recording(name: str) -> list[Event]:
    return fixture(f'claude/2.1.334/refusal/{name}')


def reader() -> CliEvents:
    return CliEvents('anthropic', BudgetTracker(Budget()), model=MODEL)


def said(event: Event) -> str:
    """The CLI's own words in the message or the result that names a refusal."""
    return event['result'] if event['type'] == 'result' else event['message']['content'][0]['text']


@pytest.mark.parametrize(
    'name,at,reason,flag',
    [
        # Refused twice (the CLI asks the same model once more) with nothing before it.
        pytest.param('first', 5, 'provider_error', FLAG, id='before any output'),
        pytest.param('later', 7, 'refusal', '', id='after a tool call'),
        # Text of the refused reply itself is the model's output too.
        pytest.param('partial', 7, 'refusal', '', id='after text of the refused reply'),
    ],
)
def test_a_refusal_ends_the_run_by_what_came_before_it(
    name: str, at: int, reason: str, flag: str
) -> None:
    events, stream = reader(), recording(name)
    stops = [events.consume(event) for event in stream]

    # Nothing before the message that names the refusal stops the run, and the result
    # after it changes nothing.
    assert stops == [None] * at + [reason] * (len(stream) - at)
    assert events.finish(1, reason) == reason
    assert said(stream[at]).startswith(ENDED)
    assert events.error == flag + said(stream[at])
    # What the CLI still printed is counted: the host reads on until the CLI has stopped.
    assert events.tracker.cost.usd == stream[-1]['total_cost_usd']
    assert 'incomplete observed CLI subtotal' in events.tracker.cost.provenance


@pytest.mark.parametrize(
    'name,reason,flag', [('later', 'refusal', ''), ('first', 'provider_error', FLAG)]
)
@pytest.mark.parametrize('kept', ['assistant', 'result'])
def test_either_event_alone_names_the_refusal(name: str, reason: str, flag: str, kept: str) -> None:
    # The CLI names the refusal on the message it writes and on its result. The host stops
    # the CLI at the first, so the second may never arrive: each must be enough alone.
    *before, written, result = recording(name)
    assert written['message']['stop_reason'] == result['stop_reason'] == 'refusal'
    named = written if kept == 'assistant' else result
    events = reader()

    assert [events.consume(event) for event in before] == [None] * len(before)
    assert events.consume(named) == reason
    assert events.finish(-9, reason) == reason
    assert events.error == flag + said(named)


def test_a_refusal_outlasts_an_event_the_reader_cannot_read() -> None:
    # A result whose usage is below what the messages reported is not read (the result
    # of a run with a subagent can be one). The refusal it names is still how the run
    # ended, and so it stays whatever comes after.
    *before, _, result = recording('later')
    events = reader()
    for event in before:
        events.consume(event)

    assert events.consume(result | {'usage': result['usage'] | {'input_tokens': 0}}) == 'refusal'
    assert events.consume({'type': 'assistant'}) == 'refusal'
    assert events.finish(1, 'refusal') == 'refusal'
    assert events.error == said(result)


@pytest.mark.parametrize('kept', ['assistant', 'result'])
def test_a_refusal_with_no_text_is_still_named(kept: str) -> None:
    # A message with no text block, or a result whose text is not text.
    *before, written, result = recording('later')
    wordless = {
        'assistant': written | {'message': written['message'] | {'content': []}},
        'result': result | {'result': ['not', 'text']},
    }[kept]
    events = reader()
    for event in before:
        events.consume(event)

    assert events.consume(wordless) == 'refusal'
    assert events.error == 'The model refused'


def test_a_stop_already_requested_outranks_a_refusal() -> None:
    # The harness is already ending the run: a refusal still on its way changes nothing.
    events = CliEvents('anthropic', BudgetTracker(Budget(max_turns=1)), model=MODEL)
    stops = [events.consume(event) for event in recording('later')]

    assert stops == [None, None] + ['turn_budget'] * 7
    assert events.finish(-9, 'turn_budget') == 'turn_budget'
    assert events.error is None


def test_a_refusal_in_another_models_reply_is_a_reply_from_another_model() -> None:
    # No recording has one: this release writes the refusal message itself. Should a reply
    # of another model carry the stop reason, the other model answering is what ends the run.
    *before, written, _ = recording('later')
    events = reader()
    for event in before:
        events.consume(event)
    other = written | {'message': written['message'] | {'model': 'claude-opus-4-8'}}

    assert events.consume(other) == 'model_mismatch'
    assert events.error == f'Requested model {MODEL}, but claude-opus-4-8 answered'


def test_a_refusal_the_cli_recovers_from_is_not_the_outcome() -> None:
    # After the first refusal the CLI asks the same model once more; here it answered.
    events, stream = reader(), recording('retried')
    assert any(event.get('refusal_retry') for event in stream)

    assert [events.consume(event) for event in stream] == [None] * len(stream)
    assert events.finish(0, None) == 'completed'
    assert events.error is None
    assert events.final_text == stream[-1]['result']


def test_a_subagents_refusal_does_not_end_the_run() -> None:
    # The CLI writes the same refusal message for a subagent, under the call that started
    # it. The main thread reads that the task failed and goes on to its last reply.
    events = reader()
    stream = recording('subagent')
    refused = [event for event in stream if (event.get('message') or {}).get('stop_reason')]
    assert [event['parent_tool_use_id'] for event in refused] == ['toolu_spike_0']
    assert refused[0]['message']['stop_reason'] == 'refusal'

    assert [events.consume(event) for event in stream] == [None] * len(stream)
    assert events.finish(0, None) == 'completed'
    assert events.error is None
    assert events.final_text == stream[-1]['result']


def test_without_the_switch_another_models_reply_is_what_ends_the_run() -> None:
    # What the switch prevents. After two refusals the CLI says it moves to another model,
    # and that model answers. The notice itself changes nothing here: the other model's
    # reply ends the run, as any reply from another model does. It came after the model's
    # own output, the refusals, so the host can't rule out the agent's doing: it is scored.
    events, stream = reader(), recording('fallback')
    notice, reply = stream[6], stream[7]
    assert notice['subtype'] == 'model_refusal_fallback'
    assert notice['fallback_model'] == reply['message']['model'] == 'claude-opus-4-8'

    stops = [events.consume(event) for event in stream]

    assert stops == [None] * 7 + ['model_mismatch'] * 2
    assert events.finish(-9, 'model_mismatch', first_action=True) == 'error'
    assert events.error == f'Requested model {MODEL}, but claude-opus-4-8 answered'


class RefusedBackend(SetupWriterBackend):
    """Hand the reader a recorded stream as the supervisor does: every event it read, and
    the first stop the reader asked for."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.stream = tuple(recording(name))

    def run_cli(self, request: CliRequest, consume: Callable[[Event], str | None]) -> CliExecution:
        stops = [consume(event) for event in self.stream]
        return CliExecution(
            events=self.stream,
            output='',
            exit_code=1,
            stop_reason=next(filter(None, stops), None),
            cli_version=request.supported_version,
        )


@pytest.mark.parametrize('name', ['later', 'partial', 'first'])
def test_a_refused_episode_is_judged_only_after_the_models_own_output(
    name: str, tmp_path: Path
) -> None:
    backend = RefusedBackend(name)
    environment = MultiTurnEnvironment(
        task='task', cli_provider_egress=True, final_verifier_code='return 1.0'
    )
    provenance = Provenance(
        env=EnvFingerprint.of(environment),
        agent=AgentMeta(name='claude-code', model=MODEL),
        provider='recorded',
        deepgym_version='test',
        started_at=datetime.now(timezone.utc),
    )
    agent = ClaudeCodeAgent(
        model=MODEL, api_key='fixture-key-not-a-secret', allow_model_credentials=True
    )

    session = Session(environment, backend)
    with TracedSession(session, environment, provenance, tmp_path / 'refused.jsonl') as traced:
        result, grade = play_episode(traced, agent, task='task', budget=Budget())
    screened = ScreenAttempt.from_result(
        grade,
        traced.trace_id,
        termination_reason=result.termination_reason,
        requested_model=MODEL,
        served_models=result.served_models,
    )
    trace = load_trace(traced.path)
    (step,) = trace.steps
    notice = said(backend.stream[-2])

    if name != 'first':  # after the model's own output: a judged 0 that names the refusal
        assert (result.termination_reason, result.error) == ('refusal', notice)
        assert grade.has_verdict and 'verify' in backend.events
        assert (screened.score, screened.passed, screened.reason) == (0.0, False, 'refusal')
    else:  # the task itself did: no verdict, and the reason says so to the gym's owner
        assert (result.termination_reason, result.error) == ('provider_error', FLAG + notice)
        assert (grade.has_verdict, grade.error_type) == (False, 'provider_error')
        assert grade.output == f'Not graded: {FLAG}{notice}'
        assert 'verify' not in backend.events
        assert (screened.score, screened.passed, screened.reason) == (None, None, 'provider_error')
    # The trace holds the outcome and the refusal's text: on the run's one step, with every
    # event the CLI printed, and as the agent's final reply.
    assert step.observation.metadata['stop_reason'] == result.termination_reason
    assert step.action.events == backend.stream
    assert trace.final_reply == result.final_text == notice
    assert trace.result == grade
