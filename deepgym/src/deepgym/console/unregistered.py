"""The gyms of yours that the registry does not hold: each run from a folder."""

from __future__ import annotations

from fastapi import APIRouter

from deepgym.console.deps import RunStoreDep, TraceIndexDep
from deepgym.console.yours import one_list, ran, unregistered

router = APIRouter(prefix='/unregistered', tags=['environments'])


@router.get('', response_model=list[str])
def list_unregistered(traces: TraceIndexDep, runs: RunStoreDep) -> list[str]:
    """List, sorted, the names the traces and runs the UI shows give gyms that no registry entry
    stands for (:func:`~deepgym.console.yours.unregistered`)."""
    with one_list:
        return unregistered(ran(traces, runs))
