"""Job routes: run an agent and model over environments in the background, then follow it."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, status

from deepgym.console.deps import JobRunnerDep, JobStoreDep, RunnerDep
from deepgym.console.environments import load_or_404
from deepgym.console.job_agents import (
    agent_options,
    check_harbor_job,
    misfit,
    provider_statuses,
    unavailable,
    unisolated,
)
from deepgym.console.schemas import (
    JobCreate,
    JobDetail,
    JobPage,
    JobProviders,
    JobSummary,
)
from deepgym.exceptions import DeepGymError
from deepgym.labels import SQLITE_MAX_INT

router = APIRouter(prefix='/jobs', tags=['jobs'])


@router.post('', response_model=JobSummary, status_code=status.HTTP_202_ACCEPTED)
def start_job(body: JobCreate, runner: RunnerDep, job_runner: JobRunnerDep) -> JobSummary:
    """Queue a job's episodes; nothing is queued if the agent or any environment can't run.

    Every episode runs model output, so a local job needs ``--allow-local-exec``.
    """
    if why := unavailable(body.agent):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=why)
    try:
        dg = runner.client(body.mode)
        runner.check_allowed(dg, custom_code=True)
        envs = [(name, load_or_404(name)) for name in body.environments]
        check_harbor_job(
            (env for _, env in envs),
            body.agent,
            dg.backend,
            strict=dg.strict,
            allow_model_credentials=body.allow_model_credentials,
        )
    except DeepGymError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    misfits = [
        why
        for name, env in envs
        if (why := misfit(name, env, body.agent) or unisolated(name, env, body.agent, dg.backend))
    ]
    if misfits:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='; '.join(misfits))
    return job_runner.submit(body, dg, envs)


@router.get('/providers', response_model=JobProviders)
def job_providers() -> JobProviders:
    """Which providers have an API key set (never the key) and the agent kinds jobs run."""
    return JobProviders(providers=provider_statuses(), agents=agent_options())


@router.get('', response_model=JobPage)
def list_jobs(
    jobs: JobStoreDep,
    offset: int = Query(0, ge=0, le=SQLITE_MAX_INT),
    limit: int | None = Query(None, ge=1, le=SQLITE_MAX_INT),
) -> JobPage:
    """List the newest jobs a page at a time (every one without *limit*) and the total."""
    return jobs.page(offset, limit)


@router.get('/{job_id}', response_model=JobDetail)
def get_job(job_id: str, jobs: JobStoreDep) -> JobDetail:
    """Return a job with every episode's state, trace id and verdict."""
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f'Job {job_id} not found')
    return job


@router.post('/{job_id}/cancel', response_model=JobSummary)
def cancel_job(job_id: str, jobs: JobStoreDep) -> JobSummary:
    """Cancel a job's queued episodes; running ones finish and keep their results."""
    job = jobs.cancel(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f'Job {job_id} not found')
    return job
