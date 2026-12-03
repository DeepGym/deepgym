"""Persist console jobs: one row per job, one per environment x repeat episode.

A job's status and totals are aggregated from its episodes whenever it is read.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple
from uuid import uuid4

from deepgym.agents.base import TerminationReason
from deepgym.console.db import connect, init_db, utc_now, verdict_columns
from deepgym.console.schemas import (
    JobCreate,
    JobDetail,
    JobEnvironmentStats,
    JobEpisode,
    JobPage,
    JobSummary,
)
from deepgym.models import RunResult

_JOB_COLUMNS = (
    'id, name, environments, agent, model, repeats, mode, provider, max_seconds, created_at, '
    'cancelled_at'
)
_EPISODE_COLUMNS = (
    'environment, repeat, status, trace_id, termination, score, passed, error_type, error, '
    'duration_ms, started_at, finished_at'
)
_KEY = 'job_id = ? AND environment = ? AND repeat = ?'
_FINISHED = "status IN ('completed', 'failed')"
# Select list of JobTotals over a group of episodes; a job always has at least one.
_TOTALS = (
    'COUNT(*) AS episode_count, '
    f'SUM({_FINISHED}) AS finished, '
    "SUM(status = 'running') AS running, "
    "SUM(status = 'queued') AS queued, "
    "SUM(status = 'cancelled') AS cancelled, "
    f'SUM({_FINISHED} AND score IS NOT NULL) AS judged, '
    'SUM(passed IS 1) AS passed, '
    f'SUM({_FINISHED} AND score IS NULL) AS no_verdict, '
    'AVG(score) AS mean_score'
)


class EpisodeKey(NamedTuple):
    """Which episode of which job: the SQL parameters of ``_KEY``."""

    job_id: str
    environment: str
    repeat: int


class JobStore:
    """Jobs and job_episodes tables of the console database."""

    def __init__(self, path: Path) -> None:
        self._path = path
        init_db(path)

    def create(self, spec: JobCreate, provider: str) -> JobSummary:
        """Queue a job and every one of its episodes.

        Args:
            spec: What the job runs.
            provider: Where its episodes will run (``DeepGym.backend``).

        Returns:
            The queued job.
        """
        job_id = uuid4().hex[:12]
        with connect(self._path) as conn:
            conn.execute(
                f'INSERT INTO jobs ({_JOB_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)',
                (job_id, spec.name, json.dumps(spec.environments), spec.agent, spec.model,
                 spec.repeats, spec.mode, provider, spec.max_seconds, utc_now()),
            )  # fmt: skip
            conn.executemany(
                'INSERT INTO job_episodes (job_id, environment, repeat, status) '
                "VALUES (?, ?, ?, 'queued')",
                [(job_id, env, n) for env in spec.environments for n in range(spec.repeats)],
            )
            (job,) = _summaries(conn, 'WHERE id = ?', (job_id,))
        return job

    def claim(self, key: EpisodeKey) -> bool:
        """Mark a queued episode running; False if it was cancelled before it could start."""
        with connect(self._path) as conn:
            cursor = conn.execute(
                f"UPDATE job_episodes SET status = 'running', started_at = ? "
                f"WHERE {_KEY} AND status = 'queued'",
                (utc_now(), *key),
            )
            return cursor.rowcount == 1

    def attach_trace(self, key: EpisodeKey, trace_id: str) -> None:
        """Record the id of the trace an episode is written to."""
        with connect(self._path) as conn:
            conn.execute(f'UPDATE job_episodes SET trace_id = ? WHERE {_KEY}', (trace_id, *key))

    def complete(
        self,
        key: EpisodeKey,
        grade: RunResult,
        termination: TerminationReason,
        error: str | None,
        duration_ms: float,
    ) -> None:
        """Record an episode's grade and why its agent stopped.

        A grade without a verdict keeps no score or pass (see :func:`verdict_columns`).
        """
        with connect(self._path) as conn:
            conn.execute(
                "UPDATE job_episodes SET status = 'completed', score = ?, passed = ?, "
                'error_type = ?, termination = ?, error = ?, duration_ms = ?, finished_at = ? '
                f'WHERE {_KEY}',
                (*verdict_columns(grade), termination, error, duration_ms, utc_now(), *key),
            )

    def fail(self, key: EpisodeKey, error_type: str, error: str, duration_ms: float) -> None:
        """Record an episode that raised before it was graded; it has no verdict."""
        with connect(self._path) as conn:
            conn.execute(
                "UPDATE job_episodes SET status = 'failed', error_type = ?, error = ?, "
                f'duration_ms = ?, finished_at = ? WHERE {_KEY}',
                (error_type, error, duration_ms, utc_now(), *key),
            )

    def termination_of(self, trace_id: str) -> TerminationReason | None:
        """Return why the agent stopped in the episode written to trace *trace_id*.

        None when no job episode was written to that trace, while that episode runs, and
        when it failed.
        """
        with connect(self._path) as conn:
            row = conn.execute(
                'SELECT termination FROM job_episodes WHERE trace_id = ?', (trace_id,)
            ).fetchone()
        return row['termination'] if row else None

    def cancel(self, job_id: str) -> JobSummary | None:
        """Cancel a job's queued episodes; those already running finish.

        Returns:
            The job, or None if unknown. A job with nothing left to run is unchanged.
        """
        now = utc_now()
        with connect(self._path) as conn:
            conn.execute(
                'UPDATE jobs SET cancelled_at = ? WHERE id = ? AND cancelled_at IS NULL '
                'AND EXISTS (SELECT 1 FROM job_episodes WHERE job_id = jobs.id '
                "AND status IN ('queued', 'running'))",
                (now, job_id),
            )
            conn.execute(
                "UPDATE job_episodes SET status = 'cancelled', finished_at = ? "
                "WHERE job_id = ? AND status = 'queued'",
                (now, job_id),
            )
            jobs = _summaries(conn, 'WHERE id = ?', (job_id,))
        return jobs[0] if jobs else None

    def fail_unfinished(self) -> int:
        """Fail episodes a previous console process left queued or running; return how many."""
        # ponytail: assumes one console process per database file, as RunStore does.
        with connect(self._path) as conn:
            cursor = conn.execute(
                "UPDATE job_episodes SET status = 'failed', error_type = 'interrupted', "
                "error = 'The DeepGym UI stopped before this episode finished.', finished_at = ? "
                "WHERE status IN ('queued', 'running')",
                (utc_now(),),
            )
            return cursor.rowcount

    def page(self, offset: int, limit: int | None) -> JobPage:
        """Return one page of jobs, newest first, with the total count.

        Args:
            offset: How many of the newest jobs to skip.
            limit: Most jobs to return; None returns every one after *offset*.
        """
        with connect(self._path) as conn:
            total = conn.execute('SELECT COUNT(*) FROM jobs').fetchone()[0]
            jobs = _summaries(
                conn,
                'ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?',
                (-1 if limit is None else limit, offset),  # SQLite: LIMIT -1 is none
            )
        return JobPage(jobs=jobs, total=total)

    def get(self, job_id: str) -> JobDetail | None:
        """Return a job with every episode and per-environment totals, or None if unknown."""
        with connect(self._path) as conn:
            jobs = _summaries(conn, 'WHERE id = ?', (job_id,))
            if not jobs:
                return None
            episodes = conn.execute(
                f'SELECT {_EPISODE_COLUMNS} FROM job_episodes WHERE job_id = ? ORDER BY rowid',
                (job_id,),
            ).fetchall()
            stats = conn.execute(
                f'SELECT environment, {_TOTALS} FROM job_episodes WHERE job_id = ? '
                'GROUP BY environment',
                (job_id,),
            ).fetchall()
        job = jobs[0]
        order = {name: index for index, name in enumerate(job.environments)}
        return JobDetail(
            **job.model_dump(),
            episodes=[JobEpisode.model_validate(dict(row)) for row in episodes],
            environment_stats=sorted(
                (JobEnvironmentStats.model_validate(dict(row)) for row in stats),
                key=lambda row: order[row.environment],
            ),
        )


def _summaries(
    conn: sqlite3.Connection, select: str, params: Sequence[str | int]
) -> list[JobSummary]:
    """The jobs *select* (a WHERE, or ORDER BY and LIMIT, clause on jobs) picks, with totals."""
    rows = conn.execute(
        f'WITH picked AS (SELECT rowid AS seq, {_JOB_COLUMNS} FROM jobs {select}) '
        f'SELECT picked.*, {_TOTALS} FROM picked JOIN job_episodes ON job_id = picked.id '
        'GROUP BY picked.id ORDER BY picked.created_at DESC, picked.seq DESC',
        params,
    ).fetchall()
    return [
        JobSummary.model_validate({**row, 'environments': json.loads(row['environments'])})
        for row in map(dict, rows)
    ]
