"""Persist console runs: queued when submitted, then updated by the runner.

Its lists, stats and groups hold the runs the UI shows (:mod:`deepgym.console.shown`): the
queued and running ones, and the finished ones graded on their own output.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Collection, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

from deepgym.console.db import connect, init_db, utc_now, verdict_columns
from deepgym.console.schemas import (
    EnvironmentStats,
    ErrorTypeCount,
    ProviderStats,
    RunDetail,
    RunGroup,
    RunGroupPage,
    RunMode,
    RunPage,
    RunSpec,
    RunStats,
    RunSummary,
    RunTotals,
)
from deepgym.console.shown import SHOWN_ERROR_SQL
from deepgym.models import RunResult
from deepgym.traces.redacted import redact_error, redact_outcome

_SUMMARY_COLUMNS = (
    'id, group_id, environment, mode, provider, reference, status, score, passed, '
    'error_type, duration_ms, created_at, finished_at, environment_sha256'
)
# Columns page() and stats() may filter on; keys are code-defined, values are bound parameters.
_FILTER_COLUMNS = frozenset({'status', 'environment', 'provider', 'group_id'})
_FINISHED = "status IN ('completed', 'failed')"
# A run the UI shows: queued, running, or judged (a pass is stored only with a verdict) with an
# error type that is no provider's (:func:`deepgym.console.shown.ui_shows`).
_SHOWN = f"(status IN ('queued', 'running') OR (passed IS NOT NULL AND {SHOWN_ERROR_SQL}))"
# The runs page(), stats() and groups() hold: those of an environment the JSON array bound to
# its one parameter leaves out.
_LISTED = 'environment NOT IN (SELECT value FROM json_each(?))'
# Select list of RunTotals over shown runs; SUM over no rows is NULL, hence the COALESCEs.
_JUDGED_MEAN = f'AVG(CASE WHEN {_FINISHED} THEN score END)'
_TOTALS = (
    'COUNT(*) AS runs, '
    f'COALESCE(SUM({_FINISHED}), 0) AS finished, '
    'COALESCE(SUM(passed = 1), 0) AS passed, '
    'COALESCE(SUM(error_type IS NOT NULL), 0) AS errors, '
    f'{_JUDGED_MEAN} AS mean_score, '
    'AVG(duration_ms) AS mean_duration_ms, '
    f'COALESCE(SUM({_FINISHED} AND score IS NOT NULL), 0) AS judged_count, '
    f'{_JUDGED_MEAN} AS judged_mean_score'
)


class RunStore:
    """Runs table of the console database."""

    def __init__(
        self, path: str | Path, unlisted: Callable[[list[str]], Collection[str]] = lambda _: ()
    ) -> None:
        """Open the runs table of the database at *path*, created if missing. *unlisted* picks,
        from the environment names the runs hold, those whose runs page(), stats() and groups()
        leave out (the starter examples); none by default. get() still reads any run."""
        self._path = path
        self._unlisted = unlisted
        init_db(path)

    def create_group(
        self, specs: Sequence[RunSpec], mode: RunMode, provider: str
    ) -> list[RunSummary]:
        """Queue one run per spec under a shared group id.

        Args:
            specs: What each run executes.
            mode: The provider mode the caller asked for.
            provider: Where the runs will execute (``DeepGym.backend``).

        Returns:
            The queued runs, in spec order.
        """
        group_id = uuid4().hex[:12]
        now = utc_now()
        runs = [
            RunSummary(
                id=uuid4().hex[:12],
                group_id=group_id,
                environment=spec.environment,
                mode=mode,
                provider=provider,
                reference=spec.reference,
                status='queued',
                created_at=now,
                environment_sha256=spec.environment_sha256,
            )
            for spec in specs
        ]
        with connect(self._path) as conn:
            conn.executemany(
                'INSERT INTO runs (id, group_id, environment, mode, provider, reference, '
                'solution, status, created_at, environment_sha256) '
                'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                [
                    (run.id, group_id, run.environment, mode, provider, spec.reference,
                     spec.solution, 'queued', now, spec.environment_sha256)
                    for run, spec in zip(runs, specs)
                ],
            )  # fmt: skip
        return runs

    def start(self, run_id: str, environment_sha256: str) -> None:
        """Mark a queued run as running, with the hash of the environment it runs now."""
        with connect(self._path) as conn:
            conn.execute(
                "UPDATE runs SET status = 'running', environment_sha256 = ? WHERE id = ?",
                (environment_sha256, run_id),
            )

    def forget_hash(self, run_id: str) -> None:
        """Clear a run's environment hash: its environment changed while it ran, so which
        definition it ran is unknown, and it compares as unverified."""
        with connect(self._path) as conn:
            conn.execute('UPDATE runs SET environment_sha256 = NULL WHERE id = ?', (run_id,))

    def complete(self, run_id: str, result: RunResult, duration_ms: float) -> None:
        """Record a finished run's verifier result, redacted (see :func:`redact_outcome`).

        A result without a verdict (``RunResult.has_verdict`` False) keeps no score or
        pass (see :func:`verdict_columns`), so the lists and stats leave the run out.
        """
        result, _ = redact_outcome(result)
        with connect(self._path) as conn:
            conn.execute(
                "UPDATE runs SET status = 'completed', score = ?, passed = ?, error_type = ?, "
                'result = ?, duration_ms = ?, finished_at = ? WHERE id = ?',
                (*verdict_columns(result), result.model_dump_json(), duration_ms, utc_now(),
                 run_id),
            )  # fmt: skip

    def fail(self, run_id: str, error_type: str, error: str, duration_ms: float) -> str:
        """Record a run that raised instead of producing a verifier result; it has no score.

        Its *error* is stored redacted (see :func:`redact_error`), and returned as stored.
        """
        with connect(self._path) as conn:
            conn.execute(
                "UPDATE runs SET status = 'failed', error_type = ?, "
                'error = ?, duration_ms = ?, finished_at = ? WHERE id = ?',
                (error_type, stored := redact_error(error), duration_ms, utc_now(), run_id),
            )
        return stored

    def fail_unfinished(self) -> int:
        """Fail runs a previous console process left queued or running; return how many.

        Returns:
            Number of runs marked failed with ``error_type='interrupted'``.
        """
        # ponytail: assumes one console process per database file.
        with connect(self._path) as conn:
            cursor = conn.execute(
                "UPDATE runs SET status = 'failed', error_type = 'interrupted', "
                "error = 'The DeepGym UI stopped before this run finished.', finished_at = ? "
                "WHERE status IN ('queued', 'running')",
                (utc_now(),),
            )
            return cursor.rowcount

    def page(self, filters: dict[str, str | None], offset: int, limit: int | None) -> RunPage:
        """Return one page of the shown runs matching every non-None filter, newest first.

        Args:
            filters: Column -> value, for status, environment, provider or group_id.
            offset: How many of the newest matching runs to skip.
            limit: Most runs to return; None returns every one after *offset*.

        Returns:
            The page, with the total count of matching runs.
        """
        where, params = self._listed(filters)
        with connect(self._path) as conn:
            total = conn.execute(f'SELECT COUNT(*) FROM runs WHERE {where}', params).fetchone()[0]
            rows = conn.execute(
                f'SELECT {_SUMMARY_COLUMNS} FROM runs WHERE {where} '
                'ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?',
                (*params, -1 if limit is None else limit, offset),  # SQLite: LIMIT -1 is none
            ).fetchall()
        runs = [RunSummary.model_validate(dict(row)) for row in rows]
        return RunPage(runs=runs, total=total)

    def stats(
        self, filters: dict[str, str | None], hours: int | None, *, by_provider: bool = False
    ) -> RunStats:
        """Aggregate the shown runs matching every non-None filter, started in the last *hours*.

        Args:
            filters: Column -> value, as for :meth:`page`.
            hours: Window length; the window just before it is totalled too, for deltas.
                None aggregates every run and has no previous window.
            by_provider: Also total the window's runs per provider.

        Returns:
            Totals, score histogram, error types and per-environment totals of the window,
            and its per-provider totals when asked for.
        """
        where, params = self._listed(filters)
        previous: tuple[str, list[str]] | None = None
        if hours is not None:
            start = datetime.now(timezone.utc) - timedelta(hours=hours)
            earlier = start - timedelta(hours=hours)
            previous = (
                f'{where} AND created_at >= ? AND created_at < ?',
                [*params, earlier.isoformat(), start.isoformat()],
            )
            where, params = f'{where} AND created_at >= ?', [*params, start.isoformat()]
        with connect(self._path) as conn:
            environments = _totals_by(conn, 'environment', where, params)
            providers = None
            if by_provider:
                rows = _totals_by(conn, 'provider', where, params)
                providers = [ProviderStats.model_validate(row) for row in rows]
            error_types = conn.execute(
                f'SELECT error_type, COUNT(*) AS count FROM runs WHERE {where} '
                'AND error_type IS NOT NULL GROUP BY error_type ORDER BY count DESC, error_type',
                params,
            ).fetchall()
            bins = [0] * 10
            for row in conn.execute(
                'SELECT MIN(CAST(score * 10 AS INTEGER), 9) AS bin, COUNT(*) AS count FROM runs '
                f'WHERE {where} AND {_FINISHED} AND score IS NOT NULL GROUP BY bin',
                params,
            ):
                bins[row['bin']] = row['count']
            return RunStats(
                hours=hours,
                current=_totals(conn, where, params),
                previous=_totals(conn, *previous) if previous else None,
                score_bins=bins,
                error_types=[ErrorTypeCount.model_validate(dict(row)) for row in error_types],
                environments=[EnvironmentStats.model_validate(row) for row in environments],
                providers=providers,
            )

    def get(self, run_id: str) -> RunDetail | None:
        """Return one run with its solution and verifier result, shown or not, or None if
        unknown."""
        with connect(self._path) as conn:
            row = conn.execute('SELECT * FROM runs WHERE id = ?', (run_id,)).fetchone()
        if row is None:
            return None
        data = dict(row)
        data['result'] = json.loads(data['result']) if data['result'] else None
        return RunDetail.model_validate(data)

    def groups(self, offset: int, limit: int | None) -> RunGroupPage:
        """Return one page of the groups of shown runs, newest first, each of those runs.

        Args:
            offset: How many of the newest groups to skip.
            limit: Most groups to return; None returns every one after *offset*.

        Returns:
            The page, with the total count of groups.
        """
        where, params = self._listed({})
        with connect(self._path) as conn:
            total = conn.execute(
                f'SELECT COUNT(DISTINCT group_id) FROM runs WHERE {where}', params
            ).fetchone()[0]
            # The environments come back as a JSON list, never a joined string: a name may
            # hold any separator.
            rows = conn.execute(
                'SELECT group_id, MIN(created_at) AS created_at, COUNT(*) AS run_count, '
                f'json_group_array(DISTINCT environment) AS environments FROM runs WHERE {where} '
                'GROUP BY group_id ORDER BY MIN(created_at) DESC, MAX(rowid) DESC '
                'LIMIT ? OFFSET ?',
                (*params, -1 if limit is None else limit, offset),  # SQLite: LIMIT -1 is none
            ).fetchall()
        groups = [
            RunGroup.model_validate(
                {**dict(row), 'environments': sorted(json.loads(row['environments']))}
            )
            for row in rows
        ]
        return RunGroupPage(groups=groups, total=total)

    def _listed(self, filters: dict[str, str | None]) -> tuple[str, list[str]]:
        """The WHERE clause, and its parameters, of the runs matching *filters* that the lists
        hold: those of an environment the store's *unlisted* does not pick."""
        with connect(self._path) as conn:
            held = [row[0] for row in conn.execute('SELECT DISTINCT environment FROM runs')]
        return _where(filters, self._unlisted(held))


def _where(filters: dict[str, str | None], unlisted: Collection[str]) -> tuple[str, list[str]]:
    """Build a WHERE clause (and its parameters) matching every shown run that matches every
    non-None filter, but those of an environment in *unlisted*.

    Raises:
        ValueError: If a filter names a column runs can't be filtered by.
    """
    active = {key: value for key, value in filters.items() if value is not None}
    unknown = active.keys() - _FILTER_COLUMNS
    if unknown:
        raise ValueError(f'Cannot filter runs by {sorted(unknown)}')
    clauses = [_SHOWN, _LISTED, *(f'{key} = ?' for key in active)]
    return ' AND '.join(clauses), [json.dumps(sorted(unlisted)), *active.values()]


def _totals(conn: sqlite3.Connection, where: str, params: Sequence[str]) -> RunTotals:
    """Total the runs matching *where*."""
    row = conn.execute(f'SELECT {_TOTALS} FROM runs WHERE {where}', params).fetchone()
    return RunTotals.model_validate(dict(row))


def _totals_by(
    conn: sqlite3.Connection,
    column: Literal['environment', 'provider'],
    where: str,
    params: Sequence[str],
) -> list[dict[str, object]]:
    """Total the runs matching *where* per value of *column*, in the order of its values."""
    rows = conn.execute(
        f'SELECT {column}, {_TOTALS} FROM runs WHERE {where} GROUP BY {column} ORDER BY {column}',
        params,
    )
    return [dict(row) for row in rows]
