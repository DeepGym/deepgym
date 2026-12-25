"""Which runs the DeepGym UI shows: only those graded on the model's own output.

A run without a verdict failed in DeepGym's pipeline or at a provider: by the reward
contract a failure that is not the policy's gets no verdict. A judged 0 whose error type a
provider can cause as much as the agent (``AMBIGUOUS_FAULT_ERRORS``) can't be told from one. Every
list, count, page and detail of the console's routes leaves both out, and a trace still
running until it is graded. Two that are not graded open all the same: the trace of a job
episode still running, so its job can be watched live, and the session of a build, which its
build's page links to. Nothing is deleted: the database and the trace files keep them, and
``deepgym traces scan`` and export read every one.
"""

from __future__ import annotations

from deepgym.models import AMBIGUOUS_FAULT_ERRORS, RunResult

SHOWN_ERROR_SQL = (
    '(error_type IS NULL OR error_type NOT IN ('
    + ', '.join(f"'{error_type}'" for error_type in sorted(AMBIGUOUS_FAULT_ERRORS))
    + '))'
)
"""The SQL test that a row's ``error_type`` is not one of ``AMBIGUOUS_FAULT_ERRORS``."""


def ui_shows(has_verdict: bool | None, error_type: str | None) -> bool:
    """Whether the UI shows a finished run with this verdict and error type."""
    return has_verdict is True and error_type not in AMBIGUOUS_FAULT_ERRORS


def ui_shows_result(result: RunResult | None) -> bool:
    """Whether the UI shows a run graded with *result*; one not graded yet (None) it doesn't."""
    return result is not None and ui_shows(result.has_verdict, result.error_type)
