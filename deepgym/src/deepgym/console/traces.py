"""Trace routes: every trace the console reads, from its database (``record_episode``) and
from the trace files ``dg.trace`` writes, as one list and one detail per trace id. Only a
trace the UI shows is listed or served (:mod:`deepgym.console.shown`).

A trace in both places is one trace: its copies are merged as ``deepgym traces export``
merges them (the one that got furthest), and copies that disagree answer 409. A stored trace
that doesn't read as one trace (copies that disagree, ids differing only in case, a row that
doesn't parse, a broken file) is left out and reported; it never fails the others.
"""

from __future__ import annotations

import binascii
from pathlib import Path as FilePath
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, Response, status

from deepgym.console.deps import (
    BuildsDirDep,
    EpisodeStoreDep,
    JobStoreDep,
    LabelStoreDep,
    TraceFilesDep,
    TraceIndexDep,
    strict_query,
)
from deepgym.console.environments import gym_titles
from deepgym.console.episode_store import EpisodeStore, HeldTraces
from deepgym.console.job_store import JobStore
from deepgym.console.schemas import (
    StoredProblems,
    TraceDetail,
    TraceFilters,
    TraceListRow,
    TracePage,
    TraceQA,
    TraceSort,
    TraceSource,
    TraceStatus,
    TraceVerdict,
)
from deepgym.console.shown import ui_shows, ui_shows_result
from deepgym.console.trace_index import TraceIndex
from deepgym.console.trace_source import merge_sources, unreadable_files, whole_traces
from deepgym.console.trace_views import (
    SCREENSHOT_HEADERS,
    Titles,
    TraceFiles,
    console_row,
    facets_of,
    grade,
    listed_rows,
    screenshot,
    sorted_rows,
    with_screenshot_urls,
)
from deepgym.factory.build_store import load_builds
from deepgym.labels import SQLITE_MAX_INT
from deepgym.qa.trace_checks import TRACE_CHECKS, check_trace
from deepgym.traces import Trace, load_trace

router = APIRouter(prefix='/traces', tags=['traces'])

_FILTERS = ('environment', 'agent', 'model', 'verdict', 'status')


def trace_filters(
    environment: list[str] | None = Query(None),
    agent: list[str] | None = Query(None),
    model: list[str] | None = Query(None),
    verdict: list[TraceVerdict] | None = Query(None),
    trace_status: list[TraceStatus] | None = Query(None, alias='status'),
    has_verdict: bool | None = None,
) -> TraceFilters:
    """Collect the list filters; repeat one (``?verdict=pass&verdict=fail``) to keep either."""
    return TraceFilters(
        environment=environment,
        agent=agent,
        model=model,
        verdict=verdict,
        status=trace_status,
        has_verdict=has_verdict,
    )


@router.get(
    '',
    response_model=TracePage,
    dependencies=[
        Depends(
            strict_query('has_verdict', 'job_id', 'sort', 'offset', 'limit', repeatable=_FILTERS)
        )
    ],
)
def list_traces(
    episodes: EpisodeStoreDep,
    index: TraceIndexDep,
    jobs: JobStoreDep,
    filters: Annotated[TraceFilters, Depends(trace_filters)],
    job_id: str | None = None,
    sort: TraceSort = 'newest',
    offset: int = Query(0, ge=0, le=SQLITE_MAX_INT),
    limit: int | None = Query(None, ge=1, le=SQLITE_MAX_INT),
) -> TracePage:
    """List matching traces a page at a time, in *sort* order (every one without *limit*),
    with each filter's values and every stored trace left out, whatever the filters.

    Each row names the job whose episode was written to its trace, and *job_id* keeps the
    traces of that one job.

    The order is set before the page is cut. Newest first is the default, and breaks every
    tie; a trace with no score, or no duration yet, comes after those that have one
    (:func:`~deepgym.console.trace_views.sorted_rows`).

    A trace is listed as its detail shows it (:func:`stored_traces`), and an id that detail
    answers 409 for is left out of the rows, the total and the filter values, and reported
    under ``conflicts``.
    """
    rows, left_out = stored_traces(episodes, index, jobs)
    matching = [row for row in rows if filters.matches(row)]
    if job_id is not None:
        matching = [row for row in matching if row.job is not None and row.job.id == job_id]
    found = sorted_rows(matching, sort)
    page = found[offset:] if limit is None else found[offset : offset + limit]
    return TracePage(traces=page, total=len(found), facets=facets_of(rows), **left_out.model_dump())


def stored_traces(
    episodes: EpisodeStore, index: TraceIndex, jobs: JobStore
) -> tuple[list[TraceListRow], StoredProblems]:
    """Return a row per stored trace the UI shows, newest first, and every stored trace
    that never read as one trace or could not be read.

    A trace's copies in the database and the traces directory are merged as its detail
    merges them, so its row shows what the detail shows.

    Args:
        episodes: The console database's episodes, some recorded from a trace.
        index: The traces directory.
        jobs: The console's jobs, whose episodes name the traces they wrote.

    Returns:
        The rows, each with its job, and the traces that never read as one trace or could not
        be read.
    """
    # ponytail: parses every stored trace per request; add summary columns if this gets slow.
    held = episodes.held_traces()
    scan = index.scan()
    # load_trace, not the TraceFiles cache: a list must not evict the trace being inspected.
    merged = merge_sources(held, scan, load_trace)
    left_out = StoredProblems(
        conflicts=list(merged.conflicts),
        unreadable=list(held.unreadable),
        unreadable_files=unreadable_files(scan, merged, ()),
    )
    rows = listed_rows(merged, _titles(episodes, held), jobs.jobs_by_trace())
    return [row for row in rows if ui_shows(row.has_verdict, row.error_type)], left_out


@router.get(
    '/{trace_id}', response_model=TraceDetail, dependencies=[Depends(strict_query('screenshots'))]
)
def get_trace(
    trace_id: str,
    request: Request,
    episodes: EpisodeStoreDep,
    labels: LabelStoreDep,
    jobs: JobStoreDep,
    index: TraceIndexDep,
    files: TraceFilesDep,
    builds: BuildsDirDep,
    screenshots: Literal['inline', 'url'] = 'inline',
) -> TraceDetail:
    """Return a whole trace, with its usage and cost totals, its earlier grades, its current
    labels, those on the episodes recorded from it and, for the trace of a job episode, why
    its agent stopped. Its screenshots are inline base64, or with ``screenshots=url`` the URL
    of ``/traces/{id}/steps/{n}/screenshot``. It names the job whose episode was written to
    it, as its list row does.

    Raises:
        HTTPException: 404 if no copy of it reads as a trace or the UI doesn't show it (one
            not graded opens only while a job episode is written to it, or as the session of a
            build), 409 if its copies disagree or another trace's id is the same but for case,
            422 if its only copy is a trace file that can't be read in full, or that holds
            another trace by the time it is read.
    """
    trace, held, sources = _load(trace_id, episodes, index, files, jobs, builds)
    if screenshots == 'url':
        trace = with_screenshot_urls(
            trace,
            lambda step: request.app.url_path_for(
                'get_trace_screenshot', trace_id=trace_id, index=step
            ),
        )
    episode_labels = [
        label
        for episode_id in held.episodes.get(trace_id, ())
        for label in labels.current('episode', episode_id)
    ]
    title = _titles(episodes, held).of(trace_id, trace.provenance.env.name)
    job, termination = jobs.job_of_trace(trace_id)
    return TraceDetail(
        **console_row(trace, sources, title, job).model_dump(),
        trace=trace,
        prior_grades=[grade(result) for result in trace.prior_results],
        labels=labels.current('trace', trace_id),
        episode_labels=sorted(episode_labels, key=lambda label: label.seq),
        unreadable=list(held.unreadable),
        termination=termination,
    )


@router.get(
    '/{trace_id}/steps/{index}/screenshot',
    response_class=Response,
    dependencies=[Depends(strict_query())],
)
def get_trace_screenshot(
    trace_id: str,
    index: Annotated[int, Path(ge=0)],
    episodes: EpisodeStoreDep,
    traces: TraceIndexDep,
    files: TraceFilesDep,
    jobs: JobStoreDep,
    builds: BuildsDirDep,
) -> Response:
    """Return the PNG at *index*: 0 for the initial observation, else what that step produced.
    A browser may keep it (``SCREENSHOT_HEADERS``): a step's screenshot never changes."""
    trace, _, _ = _load(trace_id, episodes, traces, files, jobs, builds)
    try:
        png = screenshot(trace, index)
    except binascii.Error as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f'The screenshot is not valid base64: {exc}',
        ) from exc
    if png is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='No screenshot')
    return Response(content=png, media_type='image/png', headers=SCREENSHOT_HEADERS)


@router.post('/{trace_id}/qa', response_model=TraceQA, dependencies=[Depends(strict_query())])
def run_trace_qa(
    trace_id: str,
    episodes: EpisodeStoreDep,
    traces: TraceIndexDep,
    files: TraceFilesDep,
    jobs: JobStoreDep,
    builds: BuildsDirDep,
) -> TraceQA:
    """Run every trace check (deepgym.qa.trace_checks) on one trace and return what they found."""
    trace, _, _ = _load(trace_id, episodes, traces, files, jobs, builds)
    return TraceQA(trace_id=trace_id, checks=list(TRACE_CHECKS), findings=check_trace(trace))


def _titles(episodes: EpisodeStore, held: HeldTraces) -> Titles:
    """What the titles of *held*'s traces and of the trace files are read from."""
    return Titles(gyms=gym_titles(), episodes=episodes.environments_of(held))


def _load(
    trace_id: str,
    episodes: EpisodeStore,
    index: TraceIndex,
    files: TraceFiles,
    jobs: JobStore,
    builds: FilePath,
) -> tuple[Trace, HeldTraces, list[TraceSource]]:
    """Read *trace_id* from the console database and the traces directory, merged into one
    as the list merges them (:func:`~deepgym.console.trace_source.merge_sources`).

    Returns:
        The trace, what the database holds of it, and where its copies are.

    Raises:
        HTTPException: As :func:`get_trace` documents.
    """
    held = episodes.held_traces(trace_id)
    scan = index.scan(trace_id)
    merged = merge_sources(held, scan, files.load)
    if conflict := next((c for c in merged.conflicts if c.trace_id == trace_id), None):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=conflict.detail)
    traces, failed = whole_traces(merged, scan, files.load)
    if (exc := failed.get(trace_id)) is not None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f'Trace {trace_id} could not be read: {exc}',
        ) from exc
    if trace_id not in traces:
        unreadable = f'; episodes {list(held.unreadable)} hold copies that do not read'
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f'Trace {trace_id} not found{unreadable if held.unreadable else ""}',
        )
    result = traces[trace_id].result
    # Not graded yet, the trace a job episode is written to is watched live from its job. The
    # session of a build is never graded: its build's page links to it.
    if not ui_shows_result(result) and not (
        result is None
        and (
            jobs.writing(trace_id)
            or any(build.trace_id == trace_id for build in load_builds(builds))
        )
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f'Trace {trace_id} not found'
        )
    return traces[trace_id], held, merged.sources[trace_id]
