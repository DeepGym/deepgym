"""Screen observed reward spread for a task, with optional sequential difficulty probes."""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, model_validator

from deepgym.agents.providers import SNAPSHOT_DATE
from deepgym.json_reading import read_json
from deepgym.models import Environment, MultiTurnEnvironment, RunResult
from deepgym.passk import task_difficulty
from deepgym.traces.schema import Trace, TraceMessage, environment_sha256

Task = Environment | MultiTurnEnvironment
Band = Literal['learnable', 'solved', 'out_of_reach', 'flat_partial', 'unmeasured']
GATE_THRESHOLD = 0.90
"""Rule 17 retires a task when either model earns at least this reward."""

_POLICY_FAILURES = frozenset({'output_limit', 'refusal', 'safety_check', 'error'})


def observed_models(
    agent_kind: str,
    *,
    response: Mapping | None = None,
    messages: Sequence[TraceMessage] = (),
    trace: Trace | None = None,
) -> tuple[str | None, ...]:
    """Read the provider's top-level model field once per observed assistant response."""

    def model_id(payload: Mapping) -> str | None:
        value = payload.get('model')
        return value if isinstance(value, str) and value else None

    if response is not None:
        return (model_id(response),) if response else ()
    models = []
    if agent_kind == 'claude-code' and trace is not None:
        for step in trace.steps:
            if step.action.action_type == 'cli':
                for event in step.action.events:
                    message = event.get('message')
                    if event.get('type') == 'assistant' and isinstance(message, dict):
                        models.append(model_id(message))
    elif agent_kind in ('anthropic-tool', 'openai-tool'):
        for message in messages:
            if message.role == 'assistant':
                try:
                    payload = read_json(message.content)
                except ValueError:
                    payload = None
                envelope = isinstance(payload, dict) and (
                    payload.get('object') == 'response'
                    if agent_kind == 'openai-tool'
                    else payload.get('type') == 'message' and payload.get('role') == 'assistant'
                )
                models.append(model_id(payload) if envelope else None)
    return tuple(models)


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


class ScreenAttempt(BaseModel):
    """One traced episode. An absent reward always carries the reason it could not count."""

    model_config = ConfigDict(frozen=True, strict=True, extra='forbid')

    trace_id: str = Field(min_length=1)
    score: float | None = Field(ge=0, le=1)
    passed: bool | None
    reason: str | None = Field(default=None, min_length=1)
    truncated: bool = False
    served_models: tuple[str | None, ...] = ()
    model_identity: str = 'unreported'
    effort: str | None = None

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
        termination_reason: str | None = None,
        requested_model: str | None = None,
        resolved_model: str | None = None,
        served_models: tuple[str | None, ...] = (),
        effort: str | None = None,
    ) -> ScreenAttempt:
        """Use the verifier's verdict unless a policy-ended attempt must score zero.

        A verifier failure takes precedence even if the policy ended early. A cutoff
        flag records what happened independently of whether the verifier could judge.
        """
        reason = None
        if result is None:
            reason = (
                termination_reason
                if termination_reason in ('provider_error', 'setup_error')
                else 'no_result'
            )
        elif not result.has_verdict:
            reason = result.error_type or 'verifier_error'
        elif termination_reason in ('provider_error', 'setup_error'):
            reason = termination_reason
        identity = _model_identity(requested_model, resolved_model, served_models)
        if identity in ('changed', 'mismatch'):
            reason = reason or f'model_{identity}'
        score = passed = None
        if result is not None and reason is None:
            if termination_reason in _POLICY_FAILURES:
                score, passed, reason = 0.0, False, termination_reason
            else:
                score, passed = result.score, result.passed
        return cls(
            trace_id=trace_id,
            score=score,
            passed=passed,
            reason=reason,
            truncated=termination_reason == 'output_limit' or bool(result and result.truncated),
            served_models=served_models,
            model_identity=identity,
            effort=effort,
        )


class ScreenStats(TypedDict):
    model: str
    attempted: int
    valid: int
    no_verdict: int
    no_verdict_reasons: dict[str, int]
    solved: int
    pass_rate: float | None
    pass_rate_ci95: tuple[float, float] | None
    reward_variance: float | None
    band: Band


def validate_screen_config(
    *, model: str, attempts: int, min_valid: int | None, gate: bool, second_model: str | None
) -> int:
    """Validate the plan before dispatch and return its minimum number of valid verdicts."""
    if not model.strip():
        raise ValueError('model must be nonempty')
    if type(attempts) is not int or attempts < 1:
        raise ValueError('attempts must be a positive integer')
    if min_valid is None:
        min_valid = min(6, attempts)
    if type(min_valid) is not int or not 1 <= min_valid <= attempts:
        raise ValueError('min_valid must be between 1 and attempts')
    if second_model is not None and (not gate or not second_model.strip() or second_model == model):
        raise ValueError('a second model must be distinct and can only be used with the gate')
    return min_valid


def _wilson(solved: int, valid: int) -> tuple[float, float]:
    """Two-sided 95% Wilson score interval on the observed full-reward rate."""
    rate = solved / valid
    z = statistics.NormalDist().inv_cdf(0.975)
    center = rate + z**2 / (2 * valid)
    radius = z * math.sqrt(rate * (1 - rate) / valid + z**2 / (4 * valid**2))
    scale = 1 + z**2 / valid
    return (
        0.0 if solved == 0 else (center - radius) / scale,
        1.0 if solved == valid else (center + radius) / scale,
    )


def _stats(model: str, attempts: list[ScreenAttempt], min_valid: int) -> ScreenStats:
    scores = [attempt.score for attempt in attempts if attempt.score is not None]
    valid = len(scores)
    solved = scores.count(1.0)
    band: Band = 'unmeasured'
    if valid >= min_valid:
        if min(scores) != max(scores):
            band = 'learnable'
        elif scores[0] == 1:
            band = 'solved'
        elif scores[0] == 0:
            band = 'out_of_reach'
        else:
            band = 'flat_partial'
    return {
        'model': model,
        'attempted': len(attempts),
        'valid': valid,
        'no_verdict': len(attempts) - valid,
        'no_verdict_reasons': dict(Counter(a.reason for a in attempts if a.score is None)),
        'solved': solved,
        'pass_rate': task_difficulty(valid, solved).solve_rate if valid else None,
        'pass_rate_ci95': _wilson(solved, valid) if valid else None,
        'reward_variance': statistics.pvariance(scores) if valid else None,
        'band': band,
    }


def screen_task(
    task_id: str,
    env: Task,
    run_attempt: Callable[[Task, str, int], ScreenAttempt],
    *,
    model: str,
    attempts: int | None = None,
    min_valid: int | None = None,
    gate: bool = False,
    second_model: str | None = None,
    expected_sha256: str | None = None,
) -> dict:
    """Run each round in dispatch order and return a JSON-serializable per-task record.

    A gate is provisional. Below-threshold observations invite review of the misses
    and grader; scores alone cannot establish frontier difficulty.
    """
    if attempts is None:
        attempts = 3 if gate else 8
    min_valid = validate_screen_config(
        model=model, attempts=attempts, min_valid=min_valid, gate=gate, second_model=second_model
    )
    fingerprint = expected_sha256 if expected_sha256 is not None else environment_sha256(env)

    def check_fingerprint() -> None:
        if environment_sha256(env) != fingerprint:
            raise ValueError(f'{task_id}: task changed after the screen was planned')

    samples: dict[str, list[ScreenAttempt]] = {model: []}
    if second_model is not None:
        samples[second_model] = []
    records = []
    trace_ids: set[str] = set()
    pinned: dict[str, str] = {}
    decision = 'below_threshold'
    for number in range(1, attempts + 1):
        for name, observations in samples.items():
            check_fingerprint()
            attempt = run_attempt(env, name, number)
            check_fingerprint()
            trace_id = attempt.trace_id.casefold()
            if trace_id in trace_ids:
                raise ValueError(
                    f'duplicate trace ID {attempt.trace_id!r} while screening {task_id}'
                )
            trace_ids.add(trace_id)
            snapshot = next(
                (
                    model_id
                    for model_id in attempt.served_models
                    if model_id and SNAPSHOT_DATE.search(model_id)
                ),
                None,
            )
            if snapshot and attempt.score is not None:
                conflict = None
                if name in pinned and pinned[name] != snapshot:
                    conflict = 'model_changed'
                elif name not in pinned and snapshot in pinned.values():
                    conflict = 'duplicate_gate_model'
                if conflict:
                    attempt = attempt.model_copy(
                        update={
                            'score': None,
                            'passed': None,
                            'reason': conflict,
                            'model_identity': conflict,
                        }
                    )
                else:
                    pinned[name] = snapshot
            observations.append(attempt)
            records.append({'model': name, 'number': number, **attempt.model_dump()})
            if gate and attempt.score is None:
                decision = 'unresolved'
                break
            if gate and attempt.score is not None and attempt.score >= GATE_THRESHOLD:
                decision = 'retired'
                break
        if decision != 'below_threshold':
            break
    return {
        'task_id': task_id,
        'environment_sha256': fingerprint,
        **_stats(model, samples[model], min_valid),
        'min_valid': min_valid,
        'attempts': records,
        'second_model': _stats(second_model, samples[second_model], min_valid)
        if second_model is not None
        else None,
        'gate': {'threshold': GATE_THRESHOLD, 'decision': decision, 'provisional': True}
        if gate
        else None,
    }
