"""Task set routes: group environments (or import Harbor tasks as a group), then compare solvers.

Attempts come from the trace files ``dg.trace`` writes (one per episode, by agent and
model) and from the console's runs (reference or pasted solutions).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, status

from deepgym.console.deps import RunStoreDep, TaskSetStoreDep, TraceIndexDep
from deepgym.console.leaderboard import Attempt, collect_attempts, leaderboard, task_stats
from deepgym.console.run_store import RunStore
from deepgym.console.schemas import (
    HarborImport,
    HarborImportCreate,
    InvalidTask,
    Leaderboard,
    RunSummary,
    TaskSet,
    TaskSetCreate,
    TaskSetPage,
    TaskSetSummary,
    TaskSetTasks,
    TaskSetUpdate,
)
from deepgym.console.trace_index import TraceIndex
from deepgym.exceptions import DeepGymError
from deepgym.harbor import check_tasks, dataset_root, register_tasks, task_dirs
from deepgym.labels import SQLITE_MAX_INT
from deepgym.registry import entry_label, list_environments
from deepgym.traces import TraceSummary

router = APIRouter(prefix='/tasksets', tags=['tasksets'])


@router.get('', response_model=TaskSetPage)
def list_tasksets(
    store: TaskSetStoreDep,
    traces: TraceIndexDep,
    runs: RunStoreDep,
    offset: int = Query(0, ge=0, le=SQLITE_MAX_INT),
    limit: int | None = Query(None, ge=1, le=SQLITE_MAX_INT),
) -> TaskSetPage:
    """List task sets a page at a time (every one without *limit*), each with its best model."""
    page, total = store.page(offset, limit)
    scanned, all_runs = traces.scan().traces, runs.page({}, 0, None).runs
    return TaskSetPage(tasksets=[_summary(item, scanned, all_runs) for item in page], total=total)


@router.post('', response_model=TaskSet, status_code=status.HTTP_201_CREATED)
def create_taskset(body: TaskSetCreate, store: TaskSetStoreDep) -> TaskSet:
    """Create a task set of registry environments."""
    _check_registered(body.environments)
    return store.create(body)


@router.post('/harbor-import', response_model=HarborImport, status_code=status.HTTP_201_CREATED)
def import_harbor(body: HarborImportCreate, store: TaskSetStoreDep) -> HarborImport:
    """Register the valid Harbor tasks in a local folder and group them as a new task set.

    Raises:
        HTTPException: 422 if the path is not a local folder, holds no valid task, or the
            name can't be registered.
    """
    if not Path(body.path).expanduser().is_dir():
        raise HTTPException(status_code=422, detail=f'{body.path} is not a folder on this machine')
    try:
        checks = check_tasks(task_dirs(dataset_root(body.path)))
    except DeepGymError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    valid = [check.folder for check in checks if check.task is not None]
    invalid = [
        InvalidTask(folder=check.folder.name, error=check.error or '')
        for check in checks
        if check.task is None
    ]
    if not valid:
        reasons = '; '.join(f'{task.folder}: {task.error}' for task in invalid)
        raise HTTPException(
            status_code=422,
            detail=f'No valid Harbor tasks (folders with a task.toml) in {body.path}'
            + (f': {reasons}' if reasons else ''),
        )
    try:
        register_tasks(body.name, valid)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    environments = [f'{body.name}/{folder.name}' for folder in valid]
    taskset = store.create(
        TaskSetCreate(name=body.name, description=body.description, environments=environments)
    )
    return HarborImport(taskset=taskset, invalid=invalid)


@router.get('/{taskset_id}', response_model=TaskSet)
def get_taskset(taskset_id: str, store: TaskSetStoreDep) -> TaskSet:
    """Return one task set."""
    return _found(store.get(taskset_id), taskset_id)


@router.patch('/{taskset_id}', response_model=TaskSet)
def update_taskset(taskset_id: str, body: TaskSetUpdate, store: TaskSetStoreDep) -> TaskSet:
    """Change a task set's name, description or environments."""
    if body.environments is not None:
        _check_registered(body.environments)
    return _found(store.update(taskset_id, body), taskset_id)


@router.delete('/{taskset_id}', status_code=status.HTTP_204_NO_CONTENT)
def delete_taskset(taskset_id: str, store: TaskSetStoreDep) -> None:
    """Delete a task set; its traces and runs stay."""
    if not store.delete(taskset_id):
        raise _not_found(taskset_id)


@router.get('/{taskset_id}/leaderboard', response_model=Leaderboard)
def get_leaderboard(
    taskset_id: str, store: TaskSetStoreDep, traces: TraceIndexDep, runs: RunStoreDep
) -> Leaderboard:
    """Rank every solver that attempted the task set, with per-environment totals."""
    taskset = _found(store.get(taskset_id), taskset_id)
    attempts, unreadable = _attempts(taskset, traces, runs)
    rows = leaderboard(taskset.environments, attempts)
    return Leaderboard(rows=rows, unreadable_traces=unreadable)


@router.get('/{taskset_id}/tasks', response_model=TaskSetTasks)
def get_tasks(
    taskset_id: str, store: TaskSetStoreDep, traces: TraceIndexDep, runs: RunStoreDep
) -> TaskSetTasks:
    """Total each environment of the task set across every solver."""
    taskset = _found(store.get(taskset_id), taskset_id)
    attempts, unreadable = _attempts(taskset, traces, runs)
    return TaskSetTasks(
        environments=task_stats(taskset.environments, attempts), unreadable_traces=unreadable
    )


def _attempts(taskset: TaskSet, traces: TraceIndex, runs: RunStore) -> tuple[list[Attempt], int]:
    """Return the attempts at *taskset*, and how many trace files could not be read."""
    scan = traces.scan()
    attempts = collect_attempts(taskset.environments, scan.traces, runs.page({}, 0, None).runs)
    return attempts, scan.unreadable


def _summary(
    taskset: TaskSet, traces: Sequence[TraceSummary], runs: Sequence[RunSummary]
) -> TaskSetSummary:
    """List row of *taskset*: its attempts and the model with the best mean score."""
    attempts = collect_attempts(taskset.environments, traces, runs)
    best = next(
        (
            row
            for row in leaderboard(taskset.environments, attempts)
            if row.solver.kind == 'model' and row.totals.mean_score is not None
        ),
        None,
    )
    return TaskSetSummary(
        **taskset.model_dump(),
        attempts=len(attempts),
        best_model=None if best is None else best.solver,
        best_mean_score=None if best is None else best.totals.mean_score,
    )


def _check_registered(environments: Sequence[str]) -> None:
    """Refuse environment ids the registry doesn't list.

    Raises:
        HTTPException: 422 naming the unknown ids.
    """
    unknown = set(environments) - {entry_label(entry) for entry in list_environments()}
    if unknown:
        raise HTTPException(status_code=422, detail=f'Unknown environments: {sorted(unknown)}')


def _found(taskset: TaskSet | None, taskset_id: str) -> TaskSet:
    """Return *taskset*.

    Raises:
        HTTPException: 404 if it is None.
    """
    if taskset is None:
        raise _not_found(taskset_id)
    return taskset


def _not_found(taskset_id: str) -> HTTPException:
    """The 404 for an unknown task set id."""
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND, detail=f'Task set {taskset_id} not found'
    )
