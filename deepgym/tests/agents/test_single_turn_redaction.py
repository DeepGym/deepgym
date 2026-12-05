"""A single-turn reply is graded as the model sent it and traced redacted, as every agent's
run is, the schema's own aside, so a found value never changes a field or the grade."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from deepgym import DeepGym, Environment
from deepgym.agents.base import TerminationReason
from deepgym.agents.completion import Reply
from deepgym.models import RunResult
from deepgym.redaction import MARK
from deepgym.traces import AgentMeta, EnvFingerprint, Provenance, Trace, load_trace, write_trace
from deepgym.traces.completion import grade_and_trace
from tests.agents.test_trace_redaction import KEY, REDACTED, SAID


class _Grader:
    """Stands in for DeepGym: keeps the solutions it is given and grades each *score*."""

    def __init__(self, score: float = 1.0) -> None:
        self.score = score
        self.given: list[str] = []

    def run(self, env: Environment, solution: str) -> RunResult:
        self.given.append(solution)
        return RunResult(
            score=self.score,
            passed=self.score == 1.0,
            output='ok',
            stderr='',
            exit_code=0,
            execution_time_ms=1.0,
            sandbox_id='none',
        )


def _single_turn(
    grader: DeepGym | _Grader, text: str, termination: TerminationReason, path: Path
) -> tuple[Trace, RunResult]:
    """Grade and trace one reply, write the trace to *path*, and return it, as written, with
    its grade."""
    env = Environment(task='Answer', verifier_code='return 1.0\n')
    response = {
        'content': [{'type': 'text', 'text': text}],
        'usage': {'input_tokens': 10, 'output_tokens': 5},
    }
    reply = Reply(response=response, text=text, stop_reason='end_turn', termination=termination)
    provenance = Provenance(
        env=EnvFingerprint.of(env),
        agent=AgentMeta(name='anthropic-completion', model='m'),
        provider='local',
        deepgym_version='test',
        started_at=datetime.now(timezone.utc),
    )
    trace, grade = grade_and_trace(grader, env, provenance, reply, 'anthropic')
    write_trace(trace, path)
    assert load_trace(path) == trace  # the trace in hand is the one written, redacted
    return trace, grade


def _said(trace: Trace) -> str:
    """What the model said, as the trace's message holds it."""
    return json.loads(trace.steps[0].messages[1].content)['content'][0]['text']


def test_a_key_in_a_single_turn_reply_that_was_cut_off_is_redacted(tmp_path):
    # Cut off at the output limit: a fail without running the verifier, still traced.
    trace, _ = _single_turn(DeepGym(mode='local'), SAID, 'output_limit', tmp_path / 's.jsonl')

    assert KEY not in (tmp_path / 's.jsonl').read_text() and _said(trace) == REDACTED


@pytest.mark.parametrize(
    'text,graded',
    [(f'Here:\n```python\nprint("{KEY}")\n```\n', f'print("{KEY}")\n'), (SAID, SAID)],
    ids=['fenced', 'unfenced'],
)
def test_a_single_turn_reply_is_graded_as_sent_and_kept_whole_only_in_its_action(
    tmp_path, text, graded
):
    grader = _Grader()
    trace, _ = _single_turn(grader, text, 'completed', tmp_path / 's.jsonl')

    assert grader.given == [graded]  # the verifier got the key
    assert KEY not in _said(trace) and MARK in _said(trace)
    # The action keeps what was graded, for replay: the code, or the whole reply unfenced.
    assert trace.steps[0].action.content == graded


@pytest.mark.parametrize('text', ['My answer is 41.\n', 'My answer is 41.\nTOKEN=eventstep\n'])
def test_a_found_value_that_spells_event_fields_changes_no_field_and_no_grade(tmp_path, text):
    # "eventstep" is an event's key and its value read as one: only text is redacted.
    trace, grade = _single_turn(_Grader(score=0.0), text, 'completed', tmp_path / 's.jsonl')

    assert (grade.score, grade.has_verdict) == (0.0, True)  # as for the plain reply
    assert (trace.result.score, trace.has_verdict) == (0.0, True)
    assert (MARK in _said(trace)) is ('TOKEN' in text)
