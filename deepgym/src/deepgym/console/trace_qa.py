"""Deprecated trace QA route on the trace files alone; ``POST /traces/{id}/qa`` reads both."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, status

from deepgym.console.deps import TraceIndexDep
from deepgym.console.schemas import TraceQA
from deepgym.qa.trace_checks import TRACE_CHECKS, check_trace
from deepgym.traces import TRACE_READ_ERRORS, load_trace
from deepgym.traces.schema import TRACE_ID_PATTERN

router = APIRouter(prefix='/trace-files', tags=['traces'], deprecated=True)


@router.post('/{trace_id}/qa', response_model=TraceQA)
def run_trace_qa(
    trace_id: Annotated[str, Path(pattern=TRACE_ID_PATTERN)], traces: TraceIndexDep
) -> TraceQA:
    """Run every trace check on one trace in the traces directory and return what they found.

    Raises:
        HTTPException: 404 for a trace the index doesn't hold, 422 for a bad id or a trace
            file that can't be read in full.
    """
    path = traces.path_for(trace_id)
    if path is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f'Trace {trace_id} not found'
        )
    try:
        trace = load_trace(path)
    except TRACE_READ_ERRORS as exc:
        raise HTTPException(
            status_code=422, detail=f'Trace {trace_id} could not be read: {exc}'
        ) from exc
    return TraceQA(trace_id=trace_id, checks=list(TRACE_CHECKS), findings=check_trace(trace))
