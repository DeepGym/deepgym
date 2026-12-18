"""Score a task set, or one environment as a set of one: its attempts from traces and console
runs, per solver and per environment.

Only an attempt the UI shows counts (:mod:`deepgym.console.shown`): one without a verdict, or
judged with an error type a provider can cause, is left out.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Sequence
from datetime import datetime
from math import comb
from statistics import fmean
from typing import TypeVar

from pydantic import BaseModel, ConfigDict

from deepgym.console.schemas import (
    AttemptTotals,
    EnvironmentTotals,
    LeaderboardRow,
    PassAtK,
    RunSummary,
    Solver,
    TaskStats,
)
from deepgym.console.shown import ui_shows_result
from deepgym.traces import TraceSummary

PASS_AT_K = (1, 3, 5, 10)
_FINISHED = frozenset({'completed', 'failed'})
_K = TypeVar('_K', bound=Hashable)


class Attempt(BaseModel):
    """One try at an environment of a task set, or at the one environment of a board."""

    model_config = ConfigDict(frozen=True)

    environment: str
    """The environment's id: the registry's, or the name of a gym outside the registry."""

    solver: Solver
    score: float | None
    """None without a verdict."""

    passed: bool | None
    """None without a verdict."""

    steps: int | None
    """Actions taken; None for console runs."""

    started_at: datetime


def pass_at_k(n: int, c: int, k: int) -> float | None:
    """Return the unbiased pass@k estimate for one environment (Chen et al., 2021).

    ``1 - C(n - c, k) / C(n, k)``: the chance that k attempts drawn without replacement
    from the n judged ones include at least one of the c that passed.

    Args:
        n: Judged attempts.
        c: Judged attempts that passed.
        k: Attempts drawn.

    Returns:
        The estimate, or None when fewer than k attempts were judged.

    Example:
        >>> pass_at_k(5, 1, 3)
        0.6
    """
    return None if n < k else 1.0 - comb(n - c, k) / comb(n, k)


def collect_attempts(
    environments: Sequence[str], traces: Sequence[TraceSummary], runs: Sequence[RunSummary]
) -> list[Attempt]:
    """Return every trace of *environments* and every finished console run of one that the UI
    shows.

    A trace names its environment as ``load_environment`` named it: the registry id, or
    the id's last part (its folder); a run, as it was started. A folder name two of the
    environments share is ambiguous, so its traces count for neither.

    Args:
        environments: Environment ids: a task set's, or every one a name is read among.
        traces: Trace summaries; each counts for its agent and model.
        runs: Console runs, as the run store lists them (only those shown); each counts for
            the reference or pasted solution.

    Returns:
        The attempts at those environments.
    """
    ids = _ids_by_name(environments)
    attempts: list[Attempt] = []
    for trace in traces:
        environment = ids.get(trace.provenance.env.name or '')
        if environment is None or trace.result is None or not ui_shows_result(trace.result):
            continue
        agent = trace.provenance.agent
        attempts.append(
            Attempt(
                environment=environment,
                solver=Solver(kind='model', agent=agent.name, model=agent.model),
                score=trace.result.score,
                passed=trace.result.passed,
                steps=trace.steps,
                started_at=trace.provenance.started_at,
            )
        )
    for run in runs:
        environment = ids.get(run.environment)
        if environment is None or run.status not in _FINISHED:
            continue
        attempts.append(
            Attempt(
                environment=environment,
                solver=Solver.of_run(run),
                score=run.score,
                passed=run.passed,
                steps=None,
                started_at=datetime.fromisoformat(run.created_at),
            )
        )
    return attempts


def recorded_names(environments: Sequence[str]) -> dict[str, list[str]]:
    """List the names records use for each environment (see :func:`collect_attempts`).

    Args:
        environments: Every environment id the names are read among.

    Returns:
        For each id, the id, then its folder when the folder stands for it.
    """
    names: dict[str, list[str]] = {env_id: [env_id] for env_id in environments}
    for name, env_id in _ids_by_name(environments).items():
        if name != env_id:
            names[env_id].append(name)
    return names


def tally(attempts: Sequence[Attempt]) -> AttemptTotals:
    """Total *attempts*: means over the judged ones, pass@k per environment then averaged."""
    judged = [attempt for attempt in attempts if attempt.score is not None]
    steps = [attempt.steps for attempt in attempts if attempt.steps is not None]
    passes = _group(judged, lambda attempt: attempt.environment)
    pass_at: list[PassAtK] = []
    for k in PASS_AT_K:
        estimates = [
            estimate
            for group in passes.values()
            if (estimate := pass_at_k(len(group), sum(bool(a.passed) for a in group), k))
            is not None
        ]
        pass_at.append(
            PassAtK(k=k, value=fmean(estimates) if estimates else None, environments=len(estimates))
        )
    return AttemptTotals(
        attempts=len(attempts),
        judged=len(judged),
        passed=sum(bool(attempt.passed) for attempt in judged),
        mean_score=fmean(attempt.score for attempt in judged) if judged else None,
        mean_steps=fmean(steps) if steps else None,
        pass_at=pass_at,
    )


def leaderboard(environments: Sequence[str], attempts: Sequence[Attempt]) -> list[LeaderboardRow]:
    """Rank the solvers of *attempts*: best mean score first, those without one last.

    Args:
        environments: The ranked environments' ids, in order: a task set's, or the one
            environment's.
        attempts: Their attempts (see :func:`collect_attempts`).

    Returns:
        One row per solver, each with every environment's totals in that order.
    """
    rows: list[LeaderboardRow] = []
    for solver, mine in _group(attempts, lambda attempt: attempt.solver).items():
        by_environment = _group(mine, lambda attempt: attempt.environment)
        rows.append(
            LeaderboardRow(
                solver=solver,
                totals=tally(mine),
                last_attempt_at=max(attempt.started_at for attempt in mine),
                environments_covered=len(by_environment),
                environments=[
                    EnvironmentTotals(environment=env, totals=tally(by_environment.get(env, [])))
                    for env in environments
                ],
            )
        )
    return sorted(rows, key=_rank)


def environment_leaderboard(
    name: str,
    registered: Sequence[str],
    traces: Sequence[TraceSummary],
    runs: Sequence[RunSummary],
) -> list[LeaderboardRow]:
    """Rank the solvers that attempted the one environment *name* stands for.

    *name* is read as a trace's name is, among every registered environment: an id, or a
    folder only one of them has. Any other name is an environment of its own, as a gym
    outside the registry is, and has the attempts that name it.

    Args:
        name: The environment's name.
        registered: Every registry environment id.
        traces: Trace summaries (see :func:`collect_attempts`).
        runs: Console runs.

    Returns:
        One row per solver, with that environment's totals.
    """
    environment = _ids_by_name(registered).get(name, name)
    known = registered if environment in registered else [*registered, environment]
    # ponytail: makes an attempt of every trace and run of every registered environment, then
    # keeps one environment's. Narrow the names before collecting if a store outgrows that.
    attempts = collect_attempts(known, traces, runs)
    mine = [attempt for attempt in attempts if attempt.environment == environment]
    return leaderboard([environment], mine)


def task_stats(environments: Sequence[str], attempts: Sequence[Attempt]) -> list[TaskStats]:
    """Total each environment's attempts across every solver, in the set's order."""
    by_environment = _group(attempts, lambda attempt: attempt.environment)
    stats: list[TaskStats] = []
    for env in environments:
        mine = by_environment.get(env, [])
        reference = [attempt for attempt in mine if attempt.solver.kind == 'reference']
        stats.append(
            TaskStats(
                environment=env,
                totals=tally(mine),
                score_bins=_score_bins(mine),
                reference_score_bins=_score_bins(reference),
                last_attempt_at=max((attempt.started_at for attempt in mine), default=None),
            )
        )
    return stats


def _score_bins(attempts: Sequence[Attempt]) -> list[int]:
    """Count the judged *attempts* per score tenth, a full score in the last."""
    bins = [0] * 10
    for attempt in attempts:
        if attempt.score is not None:
            bins[min(int(attempt.score * 10), 9)] += 1
    return bins


def _folder(env_id: str) -> str:
    """The last part of a registry id: the folder ``load_environment`` names it after."""
    return env_id.rsplit('/', 1)[-1]


def _ids_by_name(environments: Sequence[str]) -> dict[str, str]:
    """The id each name stands for among *environments*: an id is itself, and a folder
    stands for the one id that has it."""
    folders = Counter(_folder(env_id) for env_id in environments)
    ids = {_folder(env_id): env_id for env_id in environments if folders[_folder(env_id)] == 1}
    ids.update((env_id, env_id) for env_id in environments)
    return ids


def _group(attempts: Sequence[Attempt], key: Callable[[Attempt], _K]) -> dict[_K, list[Attempt]]:
    """Group *attempts* by *key*, in order of first appearance."""
    groups: dict[_K, list[Attempt]] = {}
    for attempt in attempts:
        groups.setdefault(key(attempt), []).append(attempt)
    return groups


def _rank(row: LeaderboardRow) -> tuple[bool, float, str]:
    """Sort key: rows with a mean score first, highest first; ties by solver id."""
    score = row.totals.mean_score
    return score is None, -(score or 0.0), row.solver.id
