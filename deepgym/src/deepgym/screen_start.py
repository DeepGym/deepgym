"""Grade a task's untouched start state, before a screen spends a model attempt on it."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from deepgym.models import MODEL_FAULT_ERRORS, MultiTurnEnvironment, RunResult
from deepgym.redaction import Scrub, redactor
from deepgym.sandbox import error_result
from deepgym.traces.redacted import redact_outcome, redacted_event
from deepgym.who_waits import NOBODY, when_free

if TYPE_CHECKING:
    from deepgym.core import DeepGym
    from deepgym.screen import Task

_TIMEOUTS = frozenset({'timeout', 'solution_timeout'})
"""A verifier that ran out of time, before it read the start state or after."""
_SANDBOX_FAILURES = frozenset({'sandbox_error', 'sandbox_full'})
_NO_ANSWER = frozenset({'solution_error', 'invalid_patch', 'patch_apply_failed'})
"""Faults the untouched work can earn on its own: an empty answer is no code to run and no
patch to apply, and a verifier may crash on missing work. A verifier that crashes after it
read the work, or a single-answer one whose verdict does not parse once it read the answer,
earns the same ``solution_error``, so these go on, and the record keeps them. Any other fault
the reward contract charges to a run (a grader or sandbox it broke) had no run to blame on
the untouched start state."""


class StartState(BaseModel):
    """The verdict on a task's untouched start state, and why it stops the task, if it does."""

    model_config = ConfigDict(frozen=True, strict=True, extra='forbid')

    score: float | None = Field(ge=0, le=1)
    """None when the start state got no verdict."""
    passed: bool | None
    error_type: str | None
    details: str
    """What the verifier or the failure said, redacted as a trace's error is."""
    stopped: str | None
    """Why the task gets no model attempt, in plain words; None when the screen goes on."""

    @classmethod
    def from_result(cls, result: RunResult, scrub: Scrub | None = None) -> StartState:
        """Read the grade of the untouched start state.

        A verifier that fails there (an error, output that does not parse, a timeout) would
        score every model attempt: once an agent acts, the reward contract makes its failure
        the agent's judged 0. A start state that passes makes every attempt a pass. Either
        stops the task. A carrying *scrub* hides in the details what it found before, too.
        """
        details = redact_outcome(result, scrub=scrub)[0].output
        judged = result.has_verdict
        return cls(
            score=result.score if judged else None,
            passed=result.passed if judged else None,
            error_type=result.error_type,
            details=details,
            stopped=_stop(result, details),
        )


def _stop(result: RunResult, details: str) -> str | None:
    """Say why *result*, the grade of the untouched start state, stops the task; None if not."""
    kind = result.error_type
    if kind == 'solution_timeout' and result.cases:
        # A call of the untouched code hung, but the verifier finished and graded each case.
        kind = 'solution_error'
    if kind in _TIMEOUTS:
        return f'the verifier did not finish on the untouched start state: {details}'
    if kind in _SANDBOX_FAILURES:
        return f'the sandbox failed on the untouched start state: {details}'
    if not result.has_verdict or kind in MODEL_FAULT_ERRORS - _NO_ANSWER:
        reason = f'{kind or "verifier_error"}: {details}'
        return f'the verifier failed on the untouched start state: {reason}'
    if result.passed:
        return 'the task is solved before the agent acts'
    return None


def grade_start_state(dg: DeepGym, env: Task) -> StartState:
    """Grade *env* as no agent touched it, calling no model.

    A session is scored as soon as it starts, with no step on its record, so it needs no
    action the task allows. A step, even a ``done``, would make a verdict that does not
    parse, or a timeout, the agent's judged 0 once the verifier read the work. A
    single-answer task gets the empty answer (a Harbor task, the empty script). Both run on
    *dg*'s backend and are graded by the task's own verifier, as its attempts are.
    """
    scrub = redactor((), carry=True)  # As a trace's: what the task or the setup names stays hidden.
    redacted_event({'task': env.task}, scrub)
    if not isinstance(env, MultiTurnEnvironment):
        (result,) = dg.run_batch(env, ['']).results  # a run that raised comes back as a result
        return StartState.from_result(result, scrub)
    try:
        with when_free(dg.session, env, player=NOBODY) as session:
            redacted_event({'observation': session.start()}, scrub)
            result = session.score()
    except Exception as exc:  # a failure, such as output that does not parse, has no verdict
        result = error_result(exc)
    return StartState.from_result(result, scrub)
