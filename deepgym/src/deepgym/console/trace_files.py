"""Trace file routes: the traces ``dg.trace`` wrote to the traces directory, listed with
filters and inspected step by step. The traces recorded into the console database are
the ``/traces`` routes'."""

from __future__ import annotations

import binascii
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, Response, status

from deepgym.console.deps import TraceFilesDep, TraceIndexDep
from deepgym.console.schemas import (
    TraceFileDetail,
    TraceFilePage,
    TraceFilters,
    TraceStatus,
    TraceVerdict,
)
from deepgym.console.trace_index import TraceIndex
from deepgym.console.trace_views import (
    TraceFiles,
    grade,
    screenshot,
    summary_of,
    trace_page,
    trace_row,
    with_screenshot_urls,
)
from deepgym.traces import TRACE_ID_PATTERN, TRACE_READ_ERRORS, Trace

router = APIRouter(prefix='/trace-files', tags=['traces'])

TraceId = Annotated[str, Path(pattern=TRACE_ID_PATTERN)]


def trace_filters(
    environment: list[str] | None = Query(None),
    agent: list[str] | None = Query(None),
    model: list[str] | None = Query(None),
    verdict: list[TraceVerdict] | None = Query(None),
    trace_status: list[TraceStatus] | None = Query(None, alias='status'),
) -> TraceFilters:
    """Collect the list filters; repeat one (``?verdict=pass&verdict=fail``) to keep either."""
    return TraceFilters(
        environment=environment, agent=agent, model=model, verdict=verdict, status=trace_status
    )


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
    trace = _load(index, files, trace_id)
    shown = with_screenshot_urls(
        trace,
        lambda step: request.app.url_path_for(
            'get_trace_screenshot', trace_id=trace_id, index=step
        ),
    )
    return TraceFileDetail(
        **trace_row(summary_of(trace)).model_dump(),
        trace=shown,
        prior_grades=[grade(result) for result in trace.prior_results],
    )


@router.get('/{trace_id}/steps/{index}/screenshot', response_class=Response)
def get_trace_screenshot(
    trace_id: TraceId,
    index: Annotated[int, Path(ge=0)],
    traces: TraceIndexDep,
    files: TraceFilesDep,
) -> Response:
    """Return the PNG at *index*: 0 for the initial observation, else what that step produced."""
    try:
        png = screenshot(_load(traces, files, trace_id), index)
    except binascii.Error as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f'The screenshot is not valid base64: {exc}',
        ) from exc
    if png is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='No screenshot')
    return Response(content=png, media_type='image/png')


def _load(traces: TraceIndex, files: TraceFiles, trace_id: str) -> Trace:
    """Load *trace_id*, or answer 404 (no such trace) or 422 (its file isn't a whole trace).

    Raises:
        HTTPException: 404 or 422, with the reason.
    """
    path = traces.path_for(trace_id)
    if path is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f'Trace {trace_id} not found'
        )
    try:
        return files.load(path)
    except TRACE_READ_ERRORS as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f'Trace {trace_id} could not be read: {exc}',
        ) from exc
