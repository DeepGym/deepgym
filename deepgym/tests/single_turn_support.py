"""Grade and trace one single-turn reply as the harness does, for tests."""

from datetime import datetime, timezone

from deepgym import DeepGym, Environment
from deepgym.agents.base import TerminationReason
from deepgym.agents.completion import Reply
from deepgym.models import RunResult
from deepgym.traces import AgentMeta, EnvFingerprint, Provenance, Trace
from deepgym.traces.completion import grade_and_trace, single_turn_prompt


def single_turn(
    grader: DeepGym,
    env: Environment,
    text: str,
    termination: TerminationReason = 'completed',
    prompt: str | None = None,
) -> tuple[Trace, RunResult]:
    """Grade and trace *text*, a reply to *env* that ended as *termination*, as the
    single-turn harness does, and return the trace with the grade. The model was sent
    *prompt*, :func:`single_turn_prompt` of *env* unless given."""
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
    sent = single_turn_prompt(env) if prompt is None else prompt
    return grade_and_trace(grader, env, provenance, reply, 'anthropic', prompt=sent)
