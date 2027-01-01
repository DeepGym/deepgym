"""One screen attempt: its verdict, its cost, and whether the model asked for served it."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from deepgym.agents.providers import SNAPSHOT_DATE
from deepgym.models import CHARGED_PROVIDER_ERRORS, CaseResult, RunResult, of_harbor
from deepgym.traces.redacted import redact_error, redact_outcome
from deepgym.traces.schema import Usd

_POLICY_FAILURES = frozenset({'output_limit', 'refusal', 'safety_check', 'error'})


def _model_identity(
    requested: str | None, resolved: str | None, served: tuple[str | None, ...]
) -> str:
    names = {name for name in served if name is not None}
    if not names:
        return 'unreported'
    # Some APIs echo an alias and others return its dated snapshot.
    snapshots = {name for name in names if SNAPSHOT_DATE.search(name)}
    aliases = {SNAPSHOT_DATE.sub('', name) for name in snapshots}
    if resolved in names and requested:
        aliases.add(requested)
    concrete = names - (aliases - snapshots)
    if len(concrete) > 1:
        return 'changed'
    reported = next(iter(concrete or names))
    expected = resolved or requested
    if expected and SNAPSHOT_DATE.search(expected) and snapshots and expected != reported:
        return 'mismatch'
    if resolved and reported not in (resolved, requested) and resolved not in aliases:
        return 'mismatch'
    if None in served:
        return 'partially_reported'
    if reported == expected:
        return 'matched'
    if expected in aliases and snapshots:
        return 'resolved_alias'
    return 'unverified_alias'


def _failed(checks: Sequence[CaseResult]) -> tuple[tuple[str, str], ...]:
    """The id and the input of each of *checks* that failed, but for one without an id and one that
    shares both with another: nobody could say whether another answer failed the same."""
    names = Counter((check.id, check.input_summary) for check in checks)
    failed = ((check.id, check.input_summary) for check in checks if not check.passed)
    return tuple(name for name in failed if name[0] and names[name] == 1)


class ScreenAttempt(BaseModel):
    """One traced episode. An absent reward always carries the reason it could not count."""

    model_config = ConfigDict(frozen=True, strict=True, extra='forbid')

    trace_id: str = Field(min_length=1)
    score: float | None = Field(ge=0, le=1)
    passed: bool | None
    reason: str | None = Field(default=None, min_length=1)
    details: str | None = None
    """What the failure said that left it without a verdict or ended it with a score of 0, redacted
    as its trace's error is."""
    checks: int = 0
    """How many checks the verifier reported. It is 0 for a Harbor task, and for a zero that the
    verifier did not give."""
    checks_passed: int = 0
    failed_checks: tuple[tuple[str, str], ...] = ()
    """The id and the input of the others, as far as they can be told apart, redacted as in the
    trace."""
    truncated: bool = False
    served_models: tuple[str | None, ...] = ()
    model_identity: str = 'unreported'
    effort: str | None = None
    cost_usd: Usd | None = None
    """The cost its trace records; None when unknown."""
    unknown_cost_reason: str | None = None
    """Why its cost is unknown, when the screen knows: a run on the host's login, say."""

    @model_validator(mode='after')
    def check_verdict(self) -> ScreenAttempt:
        if (self.score is None) != (self.passed is None):
            raise ValueError('score and pass flag must both be present or both be absent')
        if self.score is None and (self.reason is None or self.reason in _POLICY_FAILURES):
            raise ValueError('an unjudged attempt needs a no-verdict reason')
        if self.score is not None and self.reason is not None:
            if self.reason not in _POLICY_FAILURES or self.score != 0.0 or self.passed:
                raise ValueError(
                    'a judged policy failure must have zero reward and a failed verdict'
                )
        return self

    @classmethod
    def from_result(
        cls,
        result: RunResult | None,
        trace_id: str,
        *,
        recorded: RunResult | None = None,
        termination_reason: str | None = None,
        error: str | None = None,
        requested_model: str | None = None,
        resolved_model: str | None = None,
        served_models: tuple[str | None, ...] = (),
        effort: str | None = None,
        cost_usd: float | None = None,
        unknown_cost_reason: str | None = None,
    ) -> ScreenAttempt:
        """Use the verifier's verdict unless a policy-ended attempt must score zero.

        A verifier failure takes precedence even if the policy ended early. A cutoff
        flag records what happened independently of whether the verifier could judge. A
        provider failure charged to the policy (``CHARGED_PROVIDER_ERRORS``) is no miss here:
        the provider may have failed on its own, so the attempt counts as unknown. *error* is what
        the agent said of an end that scores zero: the verifier's verdict does not tell it.
        *recorded* is *result* as the trace holds it, from which the words are taken: there they
        also hide what the trace hid before.
        """
        if recorded is None and result is not None:
            recorded, _ = redact_outcome(result)
        reason = details = None
        if result is None:
            reason = (
                termination_reason
                if termination_reason in ('provider_error', 'setup_error')
                else 'no_result'
            )
        elif not result.has_verdict or result.error_type in CHARGED_PROVIDER_ERRORS:
            reason = result.error_type or 'verifier_error'
            details = recorded.output or None
        elif termination_reason in ('provider_error', 'setup_error'):
            reason = termination_reason
        identity = _model_identity(requested_model, resolved_model, served_models)
        if identity in ('changed', 'mismatch'):
            reason = reason or f'model_{identity}'
        score = passed = None
        checks: Sequence[CaseResult] = ()
        if result is not None and reason is None:
            if termination_reason in _POLICY_FAILURES:
                score, passed, reason = 0.0, False, termination_reason
                details = redact_error(error) if error else None
            else:
                score, passed = result.score, result.passed
                if not of_harbor(result):
                    checks = recorded.cases or ()
        return cls(
            trace_id=trace_id,
            score=score,
            passed=passed,
            reason=reason,
            details=details,
            checks=len(checks),
            checks_passed=sum(check.passed for check in checks),
            failed_checks=_failed(checks),
            truncated=termination_reason == 'output_limit' or bool(result and result.truncated),
            served_models=served_models,
            model_identity=identity,
            effort=effort,
            cost_usd=cost_usd,
            unknown_cost_reason=unknown_cost_reason,
        )
