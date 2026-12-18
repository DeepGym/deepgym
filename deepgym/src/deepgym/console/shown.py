"""Which runs the DeepGym UI shows: only those graded on the model's own output.

A run without a verdict failed in DeepGym's pipeline or at a provider: by the reward
contract a failure that is not the policy's gets no verdict. A judged 0 whose error type a
provider can cause as much as the agent (``HIDDEN_ERRORS``) can't be told from one. Every
list, count, page and detail of the console's routes leaves both out, and a trace still
running until it is graded; only the trace of a job episode still running opens, so its job
can be watched live. Nothing is deleted: the database and the trace files keep them, and
``deepgym traces scan`` and export read every one.
"""

from __future__ import annotations

from deepgym.models import CHARGED_PROVIDER_ERRORS, RunResult

HIDDEN_ERRORS = frozenset({'policy_sandbox_failure', *CHARGED_PROVIDER_ERRORS})
"""Model faults a provider can cause too: the sandbox died or hung after the agent acted
(an operator or the provider killing it reads the same), and the charged provider errors of
a desktop. Their 0 stands for training; the UI leaves the run out."""

SHOWN_ERROR_SQL = (
    '(error_type IS NULL OR error_type NOT IN ('
    + ', '.join(f"'{error_type}'" for error_type in sorted(HIDDEN_ERRORS))
    + '))'
)
"""The SQL test that a row's ``error_type`` is not one of ``HIDDEN_ERRORS``."""


def ui_shows(has_verdict: bool | None, error_type: str | None) -> bool:
    """Whether the UI shows a finished run with this verdict and error type."""
    return has_verdict is True and error_type not in HIDDEN_ERRORS


def ui_shows_result(result: RunResult | None) -> bool:
    """Whether the UI shows a run graded with *result*; one not graded yet (None) it doesn't."""
    return result is not None and ui_shows(result.has_verdict, result.error_type)
