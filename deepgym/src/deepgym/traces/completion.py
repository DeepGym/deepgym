"""Grade and trace a single model reply through the normal DeepGym runner."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from deepgym.agents.completion import Reply, unanswered_result
from deepgym.agents.providers import response_usage, stream_cut
from deepgym.models import Action, Environment, Observation, RunResult
from deepgym.sandbox import error_result
from deepgym.traces import Provenance, Trace, TraceMessage, TraceStep
from deepgym.traces.schema import json_text

if TYPE_CHECKING:
    from deepgym.core import DeepGym

logger = logging.getLogger(__name__)


def grade_reply(dg: DeepGym, env: Environment, answer: Reply, solution: str) -> RunResult:
    """Grade a whole answer's solution; any other reply fails or has no verdict ungraded.

    A grading run that raises has no verdict (see :func:`error_result`), as in
    ``run_batch``, so the reply is still traced.
    """
    if answer.termination != 'completed':
        return unanswered_result(answer)
    try:
        return dg.run(env, solution)
    except Exception as exc:  # noqa: BLE001 - recorded on the result as its error type
        logger.warning('Grading %s failed: %s', env.name, exc)
        return error_result(exc)


def reply_trace(
    env: Environment,
    provenance: Provenance,
    answer: Reply,
    solution: str,
    grade: RunResult,
    provider: Literal['anthropic', 'openai'],
) -> Trace:
    """The trace of one single-turn attempt: no step when no reply came back, else one
    step, applied only when the reply was whole and its solution graded."""
    graded = answer.termination == 'completed'
    usage = response_usage(answer.response, provider)
    now = datetime.now(timezone.utc)
    steps = ()
    if answer.response:
        messages = (
            TraceMessage(role='user', content=env.task),
            TraceMessage(role='assistant', content=json_text(answer.response)),
        )
        step = TraceStep(
            index=1,
            action=Action(action_type='code', content=solution),
            messages=messages,
            observation=Observation(content='', step=1, done=True) if graded else None,
            applied=graded,
            error=answer.error,
            timestamp=now,
            duration_ms=grade.execution_time_ms,
            usage=usage,
        )
        steps = (step,)
    return Trace(
        trace_id=uuid4().hex,
        task=env.task,
        provenance=provenance,
        initial_observation=Observation(content='', step=0),
        steps=steps,
        result=grade,
        error=answer.error,
        usage_complete=usage is not None and not stream_cut(answer.response),
        finished_at=now,
    )
