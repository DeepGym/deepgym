"""Build routes: what ``deepgym build`` recorded about each build, and running one again."""

from __future__ import annotations

import os
import shlex
from collections import Counter
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, status

from deepgym.console.build_files import list_files, read_file
from deepgym.console.build_rerun import start_again
from deepgym.console.build_schemas import (
    BuildDetail,
    BuildFileContent,
    BuildGate,
    BuildPage,
    BuildSession,
    BuildSummary,
)
from deepgym.console.deps import NO_QUERY, BuildsDirDep, QADirDep, RunnerDep, strict_query
from deepgym.console.responses import AsciiJSONResponse
from deepgym.factory.build_again import last_build_in
from deepgym.factory.build_ending import go_on_command
from deepgym.factory.build_record import BUILD_STATUSES, BuildRecord, BuildStatus
from deepgym.factory.build_store import load_build, load_builds, read_events
from deepgym.traces.redacted import redact_error

# An agent CLI that cuts its output inside an emoji prints half of one, which only ASCII
# JSON can carry.
router = APIRouter(prefix='/builds', tags=['builds'], default_response_class=AsciiJSONResponse)

SOURCE_NOT_KEPT = (
    'The source of this build had a part DeepGym does not keep: the query or fragment of a '
    'URL, or a value that looks like a credential. Run deepgym build from a terminal instead.'
)
LOCAL_BUILD_DISABLED = (
    'This build checks its gym with --mode local, which runs code the agent wrote on this '
    'machine. Restart deepgym console with --allow-local-exec to run it again from here, or '
    'run deepgym build from a terminal.'
)

_ENDED_EARLY = frozenset({'agent_crashed', 'agent_stopped', 'gate_not_run', 'interrupted'})
"""The statuses of a build that ended without a gym, or before its gym was checked."""


def _build_or_404(directory: Path, build_id: str) -> BuildRecord:
    record = load_build(directory, build_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f'Build {build_id} not found'
        )
    return record


def _summary(record: BuildRecord) -> BuildSummary:
    summary = BuildSummary.model_validate(record, from_attributes=True)
    if record.repair and not summary.gym:  # A repair has its gym from the start.
        summary.gym = Path(record.source).name
    return summary


def _gate(record: BuildRecord) -> BuildGate | None:
    """Return the gate's report as the build page shows it, or None before there is one."""
    report = record.report
    if report is None:
        return None
    return BuildGate(
        status=report.status,
        checks=report.redacted().checks,
        mode=record.mode,
        checked_at=report.created_at,
        environment_sha256=record.environment_sha256,
    )


def _go_on_command(record: BuildRecord, directory: Path) -> str | None:
    """Return the command that goes on with the build *record*, or None if nothing can."""
    if record.status not in _ENDED_EARLY:
        return None
    # The folder that the command names may be gone by now, or a later build may work in it.
    folder = record.gym_path or record.workspace
    last = last_build_in(directory, folder)
    if not os.path.isdir(folder) or (last and last.id != record.id):
        return None
    return go_on_command(record, directory) or None


@router.get(
    '', response_model=BuildPage, dependencies=[Depends(strict_query('status', 'offset', 'limit'))]
)
def list_builds(
    directory: BuildsDirDep,
    build_status: BuildStatus | None = Query(None, alias='status'),
    offset: int = Query(0, ge=0),
    limit: int | None = Query(None, ge=1),
) -> BuildPage:
    """List the newest builds a page at a time (every one without *limit*), with the number
    of builds in each status whatever the filter."""
    records = load_builds(directory)
    counts = Counter(record.status for record in records)
    matching = [record for record in records if build_status in (None, record.status)]
    page = matching[offset : None if limit is None else offset + limit]
    return BuildPage(
        builds=[_summary(record) for record in page],
        total=len(matching),
        counts={known: counts[known] for known in BUILD_STATUSES},
    )


@router.get('/{build_id}', response_model=BuildDetail, dependencies=NO_QUERY)
def get_build(build_id: str, directory: BuildsDirDep) -> BuildDetail:
    """Return one build: its session so far, the files in its workspace and its gate report.

    Raises:
        HTTPException: 404 if there is no such build.
    """
    record = _build_or_404(directory, build_id)
    session = None
    if record.headless:
        session = BuildSession(trace_id=record.trace_id, events=read_events(directory, build_id))
    return BuildDetail(
        **_summary(record).model_dump(),
        command=shlex.join(['deepgym', *record.arguments(headless=record.headless)]),
        go_on_command=_go_on_command(record, directory),
        workspace=record.workspace,
        gym_path=record.gym_path,
        exit_code=record.exit_code,
        error=record.error and redact_error(record.error),
        session=session,
        files=list_files(record),
        gate=_gate(record),
    )


@router.get('/{build_id}/files/{path:path}', response_model=BuildFileContent, dependencies=NO_QUERY)
def get_build_file(build_id: str, path: str, directory: BuildsDirDep) -> BuildFileContent:
    """Return one file of a build's workspace, whole; its text is null if it is not UTF-8.

    Raises:
        HTTPException: 404 if there is no such build, or *path* is not a regular file inside
            its workspace (a symbolic link is never followed); 422 if it is, but the server
            may not read it.
    """
    record = _build_or_404(directory, build_id)
    try:
        content = read_file(record, path)
    except PermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f'{path} is in the workspace, but it cannot be read: {exc.strerror}',
        ) from exc
    if content is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f'Build {build_id} has no file {path} in its workspace',
        )
    return content


@router.post(
    '/{build_id}/rerun',
    response_model=BuildSummary,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=NO_QUERY,
)
def rerun_build(
    build_id: str, directory: BuildsDirDep, qa_dir: QADirDep, runner: RunnerDep
) -> BuildSummary:
    """Start the same build again, headless, and return the new build once it has a record.

    The agent CLI it starts runs on the sign-in of the user this server runs as.

    Raises:
        HTTPException: 404 if there is no such build. 409 if it cannot be started again: its
            source was not kept whole, it would run agent-written code on this machine
            without ``--allow-local-exec``, or ``deepgym build`` refused to start.
    """
    record = _build_or_404(directory, build_id)
    if record.source_redacted:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=SOURCE_NOT_KEPT)
    if record.mode == 'local' and not runner.allow_local_exec:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=LOCAL_BUILD_DISABLED)
    try:
        started = start_again(record, directory, qa_dir)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return _summary(started)
