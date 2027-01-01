"""A screen's attempt that an error ended: whose fault that was, and what is kept of it."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING
from uuid import uuid4

from deepgym.agents.base import provider_failed
from deepgym.models import RunResult
from deepgym.sandbox import error_result
from deepgym.screen import ScreenAttempt, Task
from deepgym.traces import AgentMeta, Trace, redact_trace, write_trace

if TYPE_CHECKING:
    from deepgym.core import DeepGym
    from deepgym.traces.capture import TracedSession


def ended_by(
    exc: Exception,
    dg: DeepGym,
    env: Task,
    meta: AgentMeta,
    traced: TracedSession | None,
    unknown_cost: str | None,
) -> ScreenAttempt:
    """The attempt at *env* that *exc* ended, with the trace of its session *traced* or, if that had
    not started, one without steps."""
    grade = _ungraded(exc)
    if traced is not None and traced.path.is_file():
        trace, said = traced.trace, traced.redact_error(grade.output)
    else:
        trace = Trace(
            trace_id=uuid4().hex,
            task=env.task,
            provenance=dg.provenance(env, meta),
            result=grade,
            error=grade.output,
            finished_at=datetime.now(timezone.utc),
        )
        trace = redact_trace(trace)
        write_trace(trace)
        said = trace.error
    effort = meta.sampling.get('effort')
    return ScreenAttempt.from_result(
        grade.model_copy(update={'output': said}),
        trace.trace_id,
        termination_reason=grade.error_type,
        effort=None if effort == 'maximum' else effort,  # Which one that is, is not known then.
        cost_usd=trace.cost_usd,
        unknown_cost_reason=unknown_cost,
    )


def _ungraded(exc: Exception) -> RunResult:
    """The result of an attempt that *exc* ended. It has no verdict, and its ``error_type`` says
    whose fault it was."""
    grade = error_result(exc)
    reason = grade.error_type or 'setup_error'
    if provider_failed(exc):
        reason = 'provider_error'
    elif isinstance(exc, (ImportError, ValueError)):
        reason = 'setup_error'
    return grade.model_copy(update={'error_type': reason})
