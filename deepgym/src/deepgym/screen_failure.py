"""A screen's attempt that an error ended: whose fault that was, and what is kept of it."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING
from uuid import uuid4

from deepgym.agents.base import provider_failed
from deepgym.models import RunResult
from deepgym.sandbox import error_result
from deepgym.screen import ScreenAttempt, Task
from deepgym.traces import AgentMeta, Trace, write_trace

if TYPE_CHECKING:
    from deepgym.core import DeepGym


def ungraded(exc: Exception) -> RunResult:
    """The result of an attempt that *exc* ended. It has no verdict, and its ``error_type`` says
    whose fault it was."""
    grade = error_result(exc)
    reason = grade.error_type or 'setup_error'
    if provider_failed(exc):
        reason = 'provider_error'
    elif isinstance(exc, (ImportError, ValueError)):
        reason = 'setup_error'
    return grade.model_copy(update={'error_type': reason})


def without_steps(
    dg: DeepGym, env: Task, meta: AgentMeta, exc: Exception, unknown_cost: str | None
) -> ScreenAttempt:
    """Record an attempt at *env* that *exc* ended before it had a trace of its own."""
    grade = ungraded(exc)
    trace = Trace(
        trace_id=uuid4().hex,
        task=env.task,
        provenance=dg.provenance(env, meta),
        result=grade,
        error=grade.output,
        finished_at=datetime.now(timezone.utc),
    )
    write_trace(trace)
    return ScreenAttempt.from_result(
        grade,
        trace.trace_id,
        termination_reason=grade.error_type,
        unknown_cost_reason=unknown_cost,
    )
