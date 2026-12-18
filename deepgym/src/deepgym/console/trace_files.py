"""Deprecated trace file routes: only the trace files ``dg.trace`` wrote to the traces
directory, listed with filters and inspected step by step, those the UI shows
(:mod:`deepgym.console.shown`). ``/traces`` serves these and the traces in the console
database as one; these go once the console UI reads ``/traces``."""

from __future__ import annotations

import binascii
from collections.abc import Callable
from pathlib import Path as FilePath
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, Response, status

from deepgym.console.deps import TraceFilesDep, TraceIndexDep
from deepgym.console.schemas import TraceFileDetail, TraceFilePage, TraceFilters
from deepgym.console.shown import ui_shows_result
from deepgym.console.trace_index import TraceIndex
from deepgym.console.trace_views import (
    grade,
    screenshot,
    trace_page,
    trace_row,
    with_screenshot_urls,
)
from deepgym.console.traces import trace_filters
from deepgym.traces import TRACE_ID_PATTERN, TRACE_READ_ERRORS, Trace, TraceSummary

router = APIRouter(prefix='/trace-files', tags=['traces'], deprecated=True)

TraceId = Annotated[str, Path(pattern=TRACE_ID_PATTERN)]


@router.get('', response_model=TraceFilePage)
def list_traces(
    traces: TraceIndexDep,
    filters: Annotated[TraceFilters, Depends(trace_filters)],
    offset: int = Query(0, ge=0),
    limit: int | None = Query(None, ge=1),
) -> TraceFilePage:
    """List the newest matching traces a page at a time (every one without *limit*), with the
    total, each filter's values and how many trace files could not be read."""
    return trace_page(traces.scan(), filters, offset, limit)


@router.get('/{trace_id}', response_model=TraceFileDetail)
def get_trace(
    trace_id: TraceId, index: TraceIndexDep, files: TraceFilesDep, request: Request
) -> TraceFileDetail:
    """Return a whole trace, each screenshot replaced by the URL that serves it."""
    trace = shown_file(index, trace_id, files.load)
    shown = with_screenshot_urls(
        trace,
        lambda step: request.app.url_path_for(
            'get_trace_file_screenshot', trace_id=trace_id, index=step
        ),
    )
    return TraceFileDetail(
        **trace_row(TraceSummary.of(trace)).model_dump(),
        trace=shown,
        prior_grades=[grade(result) for result in trace.prior_results],
    )


@router.get('/{trace_id}/steps/{index}/screenshot', response_class=Response)
def get_trace_file_screenshot(
    trace_id: TraceId,
    index: Annotated[int, Path(ge=0)],
    traces: TraceIndexDep,
    files: TraceFilesDep,
) -> Response:
    """Return the PNG at *index*: 0 for the initial observation, else what that step produced."""
    try:
        png = screenshot(shown_file(traces, trace_id, files.load), index)
    except binascii.Error as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f'The screenshot is not valid base64: {exc}',
        ) from exc
    if png is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='No screenshot')
    return Response(content=png, media_type='image/png')


def shown_file(traces: TraceIndex, trace_id: str, load: Callable[[FilePath], Trace]) -> Trace:
    """Load the trace file of *trace_id* with *load*, if the UI shows that trace.

    Raises:
        HTTPException: 404 for a trace the index doesn't hold or the UI doesn't show, 422 for
            a trace file that can't be read in full.
    """
    not_found = HTTPException(
        status_code=status.HTTP_404_NOT_FOUND, detail=f'Trace {trace_id} not found'
    )
    path = traces.path_for(trace_id)
    if path is None:
        raise not_found
    try:
        trace = load(path)
    except TRACE_READ_ERRORS as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f'Trace {trace_id} could not be read: {exc}',
        ) from exc
    if not ui_shows_result(trace.result):
        raise not_found
    return trace
