"""Shared failure and run metrics for Bash submissions and CLI sessions."""

from collections.abc import Iterator
from contextlib import contextmanager

from deepgym.error_text import error_text
from deepgym.exceptions import (
    ActionError,
    SandboxExpiredError,
    infrastructure_failure_kind,
    is_infrastructure_failure,
)
from deepgym.models import HarborConditions, RunResult
from deepgym.sandbox import ExecutionResult, _judged_zero, failure_kind


def with_conditions(result: RunResult, conditions: HarborConditions) -> RunResult:
    """Keep the actual run settings even on a failure before grading."""
    metrics = {**(result.metrics or {}), **conditions.model_dump(exclude_none=True)}
    return result.model_copy(update={'metrics': metrics})


def failure_metrics(phase: str, exc: Exception) -> dict[str, str]:
    """Record the underlying cause without copying error messages into metrics."""
    cause: BaseException = exc
    while isinstance(cause, ActionError) and cause.__cause__:
        cause = cause.__cause__
    return {
        'failure_phase': phase,
        'failure_kind': infrastructure_failure_kind(cause) or failure_kind(cause),
    }


@contextmanager
def grader_setup(snapshot: bool) -> Iterator[None]:
    """A snapshot uses the agent's final disk even while the grader boots."""
    try:
        yield
    except Exception as exc:
        if not snapshot or isinstance(exc, SandboxExpiredError) or is_infrastructure_failure(exc):
            raise
        raise ActionError(f'Failed to prepare the snapshot grader: {exc}') from exc


def setup_zero(exc: ActionError, phase: str) -> ExecutionResult:
    result = _judged_zero(error_text(exc), 'policy_sandbox_failure')
    result.verifier_result.metrics = failure_metrics(phase, exc)
    return result
