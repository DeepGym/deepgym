"""Screen observed reward spread for a task, with optional sequential difficulty probes."""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Literal, TypedDict

from deepgym.agents.providers import SNAPSHOT_DATE
from deepgym.json_reading import read_json
from deepgym.models import Environment, MultiTurnEnvironment
from deepgym.passk import task_difficulty
from deepgym.screen_attempt import ScreenAttempt
from deepgym.traces.schema import Trace, TraceMessage, environment_sha256

if TYPE_CHECKING:
    from deepgym.screen_start import StartState

Task = Environment | MultiTurnEnvironment
Band = Literal['learnable', 'solved', 'out_of_reach', 'flat_partial', 'unmeasured']
GATE_THRESHOLD = 0.90
"""Rule 17 retires a task when either model earns at least this reward."""
NOT_RUN = 'not run (spend limit)'
"""Why a planned attempt has no record: the screen's spend limit kept it from starting."""
NOT_RUN_AT_LOGIN_LIMIT = 'not run (login limit)'
"""The same for the limit of the login that the model is asked with."""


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


class ScreenStats(TypedDict):
    model: str
    attempted: int
    valid: int
    no_verdict: int
    no_verdict_reasons: dict[str, int]
    policy_failures: dict[str, int]
    """Zeros the policy earned by stopping, per reason: counted in the rate, not wrong answers."""
    truncated: int
    """Attempts cut off, with or without a verdict."""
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
    # A judged attempt has a reason only when the policy stopped it (see ScreenAttempt).
    stopped = Counter(a.reason for a in attempts if a.score is not None and a.reason)
    return {
        'model': model,
        'attempted': len(attempts),
        'valid': valid,
        'no_verdict': len(attempts) - valid,
        'no_verdict_reasons': dict(Counter(a.reason for a in attempts if a.score is None)),
        'policy_failures': dict(stopped),
        'truncated': sum(attempt.truncated for attempt in attempts),
        'solved': solved,
        'pass_rate': task_difficulty(valid, solved).solve_rate if valid else None,
        'pass_rate_ci95': _wilson(solved, valid) if valid else None,
        'reward_variance': statistics.pvariance(scores) if valid else None,
        'band': band,
    }


def policy_outcomes(rows: Iterable[Mapping]) -> dict[str, dict[str, int] | int]:
    """Add up the policy failures and cut-off attempts of every model in task *rows*."""
    per_model = [stats for row in rows for stats in (row, row['second_model']) if stats]
    failures = sum((Counter(stats['policy_failures']) for stats in per_model), Counter())
    return {
        'policy_failures': dict(failures),
        'truncated': sum(stats['truncated'] for stats in per_model),
    }


def check_unchanged(task_id: str, env: Task, fingerprint: str) -> None:
    """Refuse a task whose files changed since the screen was planned.

    A task loaded from a folder reads its verifier from disk each time it runs, so an
    edit during the screen would change what the next attempt is graded by.

    Raises:
        ValueError: If *env* no longer has *fingerprint*.
    """
    if environment_sha256(env) != fingerprint:
        raise ValueError(f'{task_id}: task changed after the screen was planned')


def screen_task(
    task_id: str,
    env: Task,
    run_attempt: Callable[[Task, str, int], ScreenAttempt | str | None],
    *,
    model: str,
    attempts: int | None = None,
    min_valid: int | None = None,
    gate: bool = False,
    second_model: str | None = None,
    expected_sha256: str | None = None,
    start_state: StartState | None = None,
) -> dict:
    """Run each round in dispatch order and return a JSON-serializable per-task record.

    A gate is provisional. Below-threshold observations invite review of the misses
    and grader; scores alone cannot establish frontier difficulty.

    When *run_attempt* returns None or a reason, the attempt did not start. The record lists it
    under ``not_run`` and counts it nowhere else; a gated task stops there, unresolved.

    The record keeps *start_state*, the grade of the task's untouched start state. When it
    stops the task, no attempt runs, and a gated task is unresolved.
    """
    if attempts is None:
        attempts = 3 if gate else 8
    min_valid = validate_screen_config(
        model=model, attempts=attempts, min_valid=min_valid, gate=gate, second_model=second_model
    )
    fingerprint = expected_sha256 if expected_sha256 is not None else environment_sha256(env)
    samples: dict[str, list[ScreenAttempt]] = {model: []}
    if second_model is not None:
        samples[second_model] = []
    records = []
    not_run = []
    trace_ids: set[str] = set()
    pinned: dict[str, str] = {}
    rounds = () if start_state and start_state.stopped else range(1, attempts + 1)
    decision = 'below_threshold' if rounds else 'unresolved'
    for number in rounds:
        for name, observations in samples.items():
            check_unchanged(task_id, env, fingerprint)
            attempt = run_attempt(env, name, number)
            check_unchanged(task_id, env, fingerprint)
            if attempt is None or isinstance(attempt, str):
                not_run.append({'model': name, 'number': number, 'reason': attempt or NOT_RUN})
                if gate:
                    decision = 'unresolved'
                    break
                continue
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
        'start_state': start_state.model_dump() if start_state else None,
        **_stats(model, samples[model], min_valid),
        'min_valid': min_valid,
        'attempts': records,
        'not_run': not_run,
        'second_model': _stats(second_model, samples[second_model], min_valid)
        if second_model is not None
        else None,
        'gate': {'threshold': GATE_THRESHOLD, 'decision': decision, 'provisional': True}
        if gate
        else None,
    }
