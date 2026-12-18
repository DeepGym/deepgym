"""Persist console jobs: one row per job, one per environment x repeat episode.

A job's status and totals are aggregated whenever it is read, from the episodes the UI shows
(``_SHOWN``), so the figures on a page add up. A job with no episode shown is not listed.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple
from uuid import uuid4

from deepgym.agents.base import TerminationReason, TokenPrices
from deepgym.console.db import JOB_TOKEN_COLUMNS, connect, init_db, utc_now, verdict_columns
from deepgym.console.schemas import (
    JobCreate,
    JobDetail,
    JobEnvironmentStats,
    JobEpisode,
    JobPage,
    JobRef,
    JobSummary,
)
from deepgym.console.shown import SHOWN_ERROR_SQL
from deepgym.models import RunResult
from deepgym.traces import Trace
from deepgym.traces.redacted import redact_error, redact_outcome

_JOB_COLUMNS = (
    'id, name, environments, agent, model, repeats, mode, provider, max_seconds, max_turns, '
    'max_cost_usd, prices, created_at, cancelled_at'
)
_TOKENS = ', '.join(JOB_TOKEN_COLUMNS)
_EPISODE_COLUMNS = (
    'environment, repeat, status, trace_id, termination, score, passed, error_type, error, '
    f'duration_ms, started_at, finished_at, steps, {_TOKENS}, cost_usd, usage_complete'
)
_KEY = 'job_id = ? AND environment = ? AND repeat = ?'
_FINISHED = "status IN ('completed', 'failed')"
# An episode the UI shows (:mod:`deepgym.console.shown`): queued, running or cancelled, so the
# job's progress, or judged on its own output.
_SHOWN = f'(NOT {_FINISHED} OR (score IS NOT NULL AND {SHOWN_ERROR_SQL}))'
# An episode whose trace reported usage. Its token columns are all NULL without usage; with
# it, only a part the provider left out (the reasoning tokens) is.
_REPORTED = f'COALESCE({_TOKENS}) IS NOT NULL'
# What an episode that ended before its agent could ask a model anything counted: no step
# and no usage (its token and cost columns stay NULL), with none of it missing.
_NO_MODEL_CALL = 'steps = 0, usage_complete = 1'
# Finished episodes whose usage is not known to be whole: the trace flagged a model call, or
# the episode kept no totals at all.
_GAPS = f'SUM({_FINISHED} AND usage_complete IS NOT 1)'
# Select list of JobTotals over a group of shown episodes; the group always has one. The
# usage adds up as sum_usage adds a trace's steps: over the episodes that reported usage, with
# a part unknown once one of them left it out, and no cost once one of them has none. As on a
# trace, there is no cost either while some usage is missing.
_TOTALS = (
    'COUNT(*) AS episode_count, '
    f'SUM({_FINISHED}) AS finished, '
    "SUM(status = 'running') AS running, "
    "SUM(status = 'queued') AS queued, "
    "SUM(status = 'cancelled') AS cancelled, "
    f'SUM({_FINISHED} AND score IS NOT NULL) AS judged, '
    'SUM(passed IS 1) AS passed, '
    'SUM(passed IS 0 AND score > 0) AS partial, '
    'AVG(score) AS mean_score, '
    + ''.join(
        f'CASE WHEN SUM({_REPORTED} AND {name} IS NULL) = 0 THEN SUM({name}) END AS {name}, '
        for name in JOB_TOKEN_COLUMNS
    )
    + f'CASE WHEN {_GAPS} = 0 AND SUM({_REPORTED} AND cost_usd IS NULL) = 0 '
    'THEN SUM(cost_usd) END AS cost_usd, '
    f'{_GAPS} = 0 AS usage_complete'
)
# Each trace a job episode was written to, with the job's id and name; then one trace's.
_JOB_OF_TRACE = (
    'SELECT trace_id, jobs.id, jobs.name, termination FROM job_episodes '
    'JOIN jobs ON jobs.id = job_id '
    'WHERE trace_id IS NOT NULL'
)
_JOB_OF_ONE_TRACE = f'{_JOB_OF_TRACE} AND trace_id = ?'


class EpisodeKey(NamedTuple):
    """Which episode of which job: the SQL parameters of ``_KEY``."""

    job_id: str
    environment: str
    repeat: int


class JobStore:
    """Jobs and job_episodes tables of the console database."""

    def __init__(self, path: str | Path) -> None:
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
        prices = None if spec.prices is None else spec.prices.model_dump_json()
        with connect(self._path) as conn:
            conn.execute(
                f'INSERT INTO jobs ({_JOB_COLUMNS}) '
                'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)',
                (job_id, spec.name, json.dumps(spec.environments), spec.agent, spec.model,
                 spec.repeats, spec.mode, provider, spec.max_seconds, spec.max_turns,
                 spec.max_cost_usd, prices, utc_now()),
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

    def record_totals(self, key: EpisodeKey, trace: Trace) -> None:
        """Record what an episode's *trace* counted: its steps, the tokens its model calls
        reported, what they cost and whether any call's usage is missing (``Trace.usage``,
        ``cost_usd`` and ``usage_complete``). No tokens when the trace reported none."""
        usage = trace.usage
        tokens = dict.fromkeys(JOB_TOKEN_COLUMNS) if usage is None else usage.model_dump()
        with connect(self._path) as conn:
            conn.execute(
                'UPDATE job_episodes SET steps = ?, cost_usd = ?, usage_complete = ?, '
                f'{", ".join(f"{name} = ?" for name in JOB_TOKEN_COLUMNS)} WHERE {_KEY}',
                (len(trace.steps), trace.cost_usd, trace.usage_complete)
                + tuple(tokens[name] for name in JOB_TOKEN_COLUMNS)
                + key,
            )

    def record_no_model_call(self, key: EpisodeKey) -> None:
        """Record that an episode ended before its agent could ask a model anything, such as
        one whose sandbox never started: it took no step and used nothing, and no usage is
        missing, so it leaves its job's totals whole."""
        with connect(self._path) as conn:
            conn.execute(f'UPDATE job_episodes SET {_NO_MODEL_CALL} WHERE {_KEY}', key)

    def complete(
        self,
        key: EpisodeKey,
        grade: RunResult,
        termination: TerminationReason,
        error: str | None,
        duration_ms: float,
    ) -> None:
        """Record an episode's grade, redacted with *error*, and why its agent stopped.

        A grade without a verdict keeps no score or pass (see :func:`verdict_columns`).
        """
        grade, error = redact_outcome(grade, error)
        with connect(self._path) as conn:
            conn.execute(
                "UPDATE job_episodes SET status = 'completed', score = ?, passed = ?, "
                'error_type = ?, termination = ?, error = ?, duration_ms = ?, finished_at = ? '
                f'WHERE {_KEY}',
                (*verdict_columns(grade), termination, error, duration_ms, utc_now(), *key),
            )

    def fail(self, key: EpisodeKey, error_type: str, error: str, duration_ms: float) -> str:
        """Record an episode that raised before grading: no verdict. Return its error, redacted."""
        with connect(self._path) as conn:
            conn.execute(
                "UPDATE job_episodes SET status = 'failed', error_type = ?, error = ?, "
                f'duration_ms = ?, finished_at = ? WHERE {_KEY}',
                (error_type, stored := redact_error(error), duration_ms, utc_now(), *key),
            )
        return stored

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
        """Fail episodes a previous console process left queued or running; return how many.

        A queued one never started, so it is recorded as having asked no model anything. A
        running one keeps no totals: what its agent used by then is not known.
        """
        # ponytail: assumes one console process per database file, as RunStore does.
        with connect(self._path) as conn:
            conn.execute(f"UPDATE job_episodes SET {_NO_MODEL_CALL} WHERE status = 'queued'")
            return conn.execute(
                "UPDATE job_episodes SET status = 'failed', error_type = 'interrupted', "
                "error = 'The DeepGym UI stopped before this episode finished.', finished_at = ? "
                "WHERE status IN ('queued', 'running')",
                (utc_now(),),
            ).rowcount

    def page(self, offset: int, limit: int | None) -> JobPage:
        """Return one page of the jobs with an episode shown, newest first, with the total.

        Args:
            offset: How many of the newest jobs to skip.
            limit: Most jobs to return; None returns every one after *offset*.
        """
        with connect(self._path) as conn:
            total = conn.execute(
                f'SELECT COUNT(DISTINCT job_id) FROM job_episodes WHERE {_SHOWN}'
            ).fetchone()[0]
            jobs = _summaries(
                conn,
                # The page is cut from the jobs _summaries keeps.
                f'WHERE EXISTS (SELECT 1 FROM job_episodes WHERE job_id = jobs.id AND {_SHOWN}) '
                'ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?',
                (-1 if limit is None else limit, offset),  # SQLite: LIMIT -1 is none
            )
        return JobPage(jobs=jobs, total=total)

    def jobs_by_trace(self) -> dict[str, JobRef]:
        """Return the job of every trace a job episode was written to, by trace id."""
        with connect(self._path) as conn:
            rows = conn.execute(_JOB_OF_TRACE).fetchall()
        return {row['trace_id']: JobRef(id=row['id'], name=row['name']) for row in rows}

    def job_of_trace(self, trace_id: str) -> tuple[JobRef | None, TerminationReason | None]:
        """Return the job whose episode was written to trace *trace_id*, and why that
        episode's agent stopped.

        Both are None when no job episode was written to that trace. The reason is also None
        while that episode runs, and when it failed.
        """
        with connect(self._path) as conn:
            row = conn.execute(_JOB_OF_ONE_TRACE, (trace_id,)).fetchone()
        if row is None:
            return None, None
        return JobRef(id=row['id'], name=row['name']), row['termination']

    def writing(self, trace_id: str) -> bool:
        """Whether a job episode still running is being written to trace *trace_id*."""
        with connect(self._path) as conn:
            row = conn.execute(
                "SELECT 1 FROM job_episodes WHERE trace_id = ? AND status = 'running'",
                (trace_id,),
            ).fetchone()
        return row is not None

    def get(self, job_id: str) -> JobDetail | None:
        """Return a job with every episode shown and per-environment totals, or None if
        unknown or none of its episodes is shown."""
        with connect(self._path) as conn:
            jobs = _summaries(conn, 'WHERE id = ?', (job_id,))
            if not jobs:
                return None
            episodes = conn.execute(
                f'SELECT {_EPISODE_COLUMNS} FROM job_episodes WHERE job_id = ? AND {_SHOWN} '
                'ORDER BY rowid',
                (job_id,),
            ).fetchall()
            stats = conn.execute(
                f'SELECT environment, {_TOTALS} FROM job_episodes WHERE job_id = ? AND {_SHOWN} '
                'GROUP BY environment',
                (job_id,),
            ).fetchall()
        job = jobs[0]
        order = {name: index for index, name in enumerate(job.environments)}
        return JobDetail(
            **dict(job),  # its fields as read, so its prices are not checked again
            episodes=[JobEpisode.model_validate(_fields(row)) for row in episodes],
            environment_stats=sorted(
                (JobEnvironmentStats.model_validate(_fields(row)) for row in stats),
                key=lambda row: order[row.environment],
            ),
        )


def _summaries(
    conn: sqlite3.Connection, select: str, params: Sequence[str | int]
) -> list[JobSummary]:
    """The jobs *select* (a WHERE, or ORDER BY and LIMIT, clause on jobs) picks, with totals;
    a job with no episode shown is left out."""
    rows = conn.execute(
        f'WITH picked AS (SELECT rowid AS seq, {_JOB_COLUMNS} FROM jobs {select}) '
        f'SELECT picked.*, {_TOTALS} FROM picked JOIN job_episodes ON job_id = picked.id '
        f'AND {_SHOWN} GROUP BY picked.id '
        'ORDER BY picked.created_at DESC, picked.seq DESC',
        params,
    ).fetchall()
    return [
        JobSummary.model_validate(
            {
                **_fields(row),
                'environments': json.loads(row['environments']),
                'prices': None if row['prices'] is None else _stored_prices(row['prices']),
            }
        )
        for row in rows
    ]


def _stored_prices(text: str) -> TokenPrices:
    """Return the prices a job was stored with, as written: a job that an earlier version stored
    with a rate above ``MAX_USD_PER_MILLION`` still reads, and with it every other job."""
    return TokenPrices.model_construct(**json.loads(text))


def _fields(row: sqlite3.Row) -> dict[str, object]:
    """Return *row* as model fields: its token columns as one ``usage``, None without tokens."""
    fields = dict(row)
    tokens = {name: fields.pop(name) for name in JOB_TOKEN_COLUMNS}
    fields['usage'] = tokens if any(count is not None for count in tokens.values()) else None
    return fields
