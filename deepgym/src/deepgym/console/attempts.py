"""Attempt routes: every attempt at any environment as one list, whoever made it.

A trace is an attempt by its agent and model. A console run is an attempt by the
environment's reference solution or by a pasted one. ``/traces`` and ``/runs`` each list one
of the two; this lists both, so a page can show, filter and count them together.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Query

from deepgym.console.deps import (
    EpisodeStoreDep,
    JobStoreDep,
    RunStoreDep,
    TraceIndexDep,
    strict_query,
)
from deepgym.console.environments import gym_titles
from deepgym.console.schemas import (
    AttemptFilters,
    AttemptPage,
    AttemptRow,
    AttemptStatus,
    Grade,
    RunSummary,
    Solver,
    SolverKind,
    TraceListRow,
    TraceSort,
    TraceVerdict,
)
from deepgym.console.trace_views import count_each, facets_of, sorted_rows, verdict_of
from deepgym.console.traces import stored_traces
from deepgym.labels import SQLITE_MAX_INT

router = APIRouter(prefix='/attempts', tags=['attempts'])

_FILTERS = ('kind', 'environment', 'agent', 'model', 'verdict', 'status', 'provider', 'job_id')


def attempt_filters(
    environment: list[str] | None = Query(None),
    agent: list[str] | None = Query(None),
    model: list[str] | None = Query(None),
    verdict: list[TraceVerdict] | None = Query(None),
    attempt_status: list[AttemptStatus] | None = Query(None, alias='status'),
    provider: list[str] | None = Query(None),
    job_id: list[str] | None = Query(None),
    group_id: str | None = None,
) -> AttemptFilters:
    """Collect the list filters but the one on kind; repeat one to keep either value."""
    return AttemptFilters(
        environment=environment,
        agent=agent,
        model=model,
        verdict=verdict,
        status=attempt_status,
        provider=provider,
        job_id=job_id,
        group_id=group_id,
    )


@router.get(
    '',
    response_model=AttemptPage,
    dependencies=[
        Depends(strict_query('group_id', 'sort', 'offset', 'limit', repeatable=_FILTERS))
    ],
)
def list_attempts(
    episodes: EpisodeStoreDep,
    index: TraceIndexDep,
    jobs: JobStoreDep,
    runs: RunStoreDep,
    filters: Annotated[AttemptFilters, Depends(attempt_filters)],
    kind: list[SolverKind] | None = Query(None),
    sort: TraceSort = 'newest',
    offset: int = Query(0, ge=0, le=SQLITE_MAX_INT),
    limit: int | None = Query(None, ge=1, le=SQLITE_MAX_INT),
) -> AttemptPage:
    """List matching attempts a page at a time, in *sort* order (every one without *limit*):
    the stored traces as ``/traces`` lists them, and the console's solution runs, queued
    and running ones included.

    The order is set before the page is cut, as on ``/traces``: newest first is the default
    and breaks every tie, and an attempt without the number it is ranked on (a solution run
    has no steps) comes after those that have one. ``counts`` says how many attempts each
    solver kind has under the other filters, whichever kinds are asked for. A stored trace
    left out is reported as ``/traces`` reports it.

    Raises:
        HTTPException: 422 for an unknown query parameter, or one given twice that is not
            a filter on kind, environment, agent, model, verdict, status, provider or job.
    """
    traces, left_out = stored_traces(episodes, index, jobs)
    gyms = gym_titles()
    # ponytail: reads every stored run per request, as the task set routes do; page both
    # stores in SQL if the list gets slow.
    # Each store lists newest first and the sort is stable, so the attempts of one instant
    # keep the order of their own list: a group's runs are listed as ``/runs`` lists them.
    rows = sorted(
        [*map(_of_trace, traces), *(_of_run(run, gyms) for run in runs.page({}, 0, None).runs)],
        key=lambda row: row.started_at,
        reverse=True,
    )
    listed = [row for row in rows if filters.matches(row)]
    found = sorted_rows([row for row in listed if kind is None or row.solver.kind in kind], sort)
    return AttemptPage(
        attempts=found[offset:] if limit is None else found[offset : offset + limit],
        total=len(found),
        counts=count_each(SolverKind, (row.solver.kind for row in listed)),
        facets=facets_of(rows),
        **left_out.model_dump(),
    )


def _of_trace(row: TraceListRow) -> AttemptRow:
    """Return the attempt a stored trace is: its agent and model's."""
    return AttemptRow(
        **row.model_dump(include=set(Grade.model_fields)),
        id=f'trace:{row.trace_id}',
        solver=Solver(kind='model', agent=row.agent, model=row.model),
        environment=row.environment,
        title=row.title,
        status='completed' if row.status == 'complete' else 'incomplete',
        provider=row.provider,
        verdict=row.verdict,
        steps=row.steps,
        duration_ms=row.duration_ms,
        started_at=row.started_at,
        trace_id=row.trace_id,
        job=row.job,
    )


def _of_run(run: RunSummary, gyms: Mapping[str, str]) -> AttemptRow:
    """Return the attempt a console run is: the reference solution's, or a pasted one's,
    titled by *gyms* (:func:`~deepgym.console.environments.gym_titles`)."""
    graded = Grade(
        # None while the run is queued or running: nothing judged it yet.
        has_verdict=bool(run.has_verdict),
        score=run.score,
        passed=run.passed,
        error_type=run.error_type,
    )
    return AttemptRow(
        **graded.model_dump(),
        id=f'run:{run.id}',
        solver=Solver.of_run(run),
        environment=run.environment,
        title=gyms.get(run.environment) or run.environment,
        status=run.status,
        provider=run.provider,
        verdict=verdict_of(graded),
        duration_ms=run.duration_ms,
        started_at=datetime.fromisoformat(run.created_at),
        run_id=run.id,
        group_id=run.group_id,
    )
