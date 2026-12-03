"""FastAPI dependencies: the stores, runners and trace index that create_app puts on app.state,
and a strict query-parameter check."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection
from pathlib import Path
from typing import Annotated

from fastapi import Depends, HTTPException, Request

from deepgym.console.episode_store import EpisodeStore
from deepgym.console.job_runner import JobRunner
from deepgym.console.job_store import JobStore
from deepgym.console.label_store import LabelStore
from deepgym.console.queue_store import QueueStore
from deepgym.console.run_store import RunStore
from deepgym.console.runner import Runner
from deepgym.console.taskset_store import TaskSetStore
from deepgym.console.trace_index import TraceIndex
from deepgym.console.trace_views import TraceFiles


def strict_query(*names: str, repeatable: Collection[str] = ()) -> Callable[[Request], None]:
    """Return a dependency that refuses query parameters other than *names* and
    *repeatable*, and any but those given twice, with 422, so a mistyped or repeated
    parameter fails instead of being ignored."""
    allowed = frozenset(names) | frozenset(repeatable)

    def check(request: Request) -> None:
        counts = Counter(name for name, _ in request.query_params.multi_items())
        unknown = sorted(counts.keys() - allowed)
        repeated = sorted(
            name for name, count in counts.items() if count > 1 and name not in repeatable
        )
        if unknown:
            raise HTTPException(
                status_code=422,
                detail=f'Unknown query parameters {unknown}; known: {sorted(allowed)}',
            )
        if repeated:
            raise HTTPException(
                status_code=422, detail=f'Query parameters given more than once: {repeated}'
            )

    return check


NO_QUERY = (Depends(strict_query()),)
"""The dependencies of a route that takes no query parameters."""


def get_run_store(request: Request) -> RunStore:
    """Return the app's run store."""
    return request.app.state.runs


def get_episode_store(request: Request) -> EpisodeStore:
    """Return the app's episode store."""
    return request.app.state.episodes


def get_label_store(request: Request) -> LabelStore:
    """Return the app's label store."""
    return request.app.state.labels


def get_queue_store(request: Request) -> QueueStore:
    """Return the app's review queue store."""
    return request.app.state.queues


def get_runner(request: Request) -> Runner:
    """Return the app's background runner."""
    return request.app.state.runner


def get_taskset_store(request: Request) -> TaskSetStore:
    """Return the app's task set store."""
    return request.app.state.tasksets


def get_trace_index(request: Request) -> TraceIndex:
    """Return the app's index of trace files."""
    return request.app.state.traces


def get_job_store(request: Request) -> JobStore:
    """Return the app's job store."""
    return request.app.state.jobs


def get_job_runner(request: Request) -> JobRunner:
    """Return the app's background job runner."""
    return request.app.state.job_runner


def get_trace_files(request: Request) -> TraceFiles:
    """Return the app's loader of whole trace files."""
    return request.app.state.trace_files


def get_qa_dir(request: Request) -> Path:
    """Return the directory QA reports are read from."""
    return request.app.state.qa_dir


def get_datasets_dir(request: Request) -> Path:
    """Return the directory datasets are built into and verified in."""
    return request.app.state.datasets_dir


def get_builds_dir(request: Request) -> Path:
    """Return the directory build records are read from."""
    return request.app.state.builds_dir


RunStoreDep = Annotated[RunStore, Depends(get_run_store)]
EpisodeStoreDep = Annotated[EpisodeStore, Depends(get_episode_store)]
LabelStoreDep = Annotated[LabelStore, Depends(get_label_store)]
QueueStoreDep = Annotated[QueueStore, Depends(get_queue_store)]
RunnerDep = Annotated[Runner, Depends(get_runner)]
TaskSetStoreDep = Annotated[TaskSetStore, Depends(get_taskset_store)]
TraceIndexDep = Annotated[TraceIndex, Depends(get_trace_index)]
JobStoreDep = Annotated[JobStore, Depends(get_job_store)]
JobRunnerDep = Annotated[JobRunner, Depends(get_job_runner)]
TraceFilesDep = Annotated[TraceFiles, Depends(get_trace_files)]
QADirDep = Annotated[Path, Depends(get_qa_dir)]
DatasetsDirDep = Annotated[Path, Depends(get_datasets_dir)]
BuildsDirDep = Annotated[Path, Depends(get_builds_dir)]
