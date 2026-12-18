"""Deprecated trace QA route on the trace files alone; ``POST /traces/{id}/qa`` reads both."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Path

from deepgym.console.deps import TraceIndexDep
from deepgym.console.schemas import TraceQA
from deepgym.console.trace_files import shown_file
from deepgym.qa.trace_checks import TRACE_CHECKS, check_trace
from deepgym.traces import load_trace
from deepgym.traces.schema import TRACE_ID_PATTERN

router = APIRouter(prefix='/trace-files', tags=['traces'], deprecated=True)


@router.post('/{trace_id}/qa', response_model=TraceQA)
def run_trace_qa(
    trace_id: Annotated[str, Path(pattern=TRACE_ID_PATTERN)], traces: TraceIndexDep
) -> TraceQA:
    """Run every trace check on one trace in the traces directory and return what they found.

    Raises:
        HTTPException: 404 for a trace the index doesn't hold or the UI doesn't show, 422 for
            a bad id or a trace file that can't be read in full.
    """
    trace = shown_file(traces, trace_id, load_trace)
    return TraceQA(trace_id=trace_id, checks=list(TRACE_CHECKS), findings=check_trace(trace))
