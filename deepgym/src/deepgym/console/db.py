"""SQLite file behind the console: runs, jobs, recorded episodes, their screenshots, task
sets, labels and review queues."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from deepgym.models import RunResult, is_verdict
from deepgym.traces import Trace, Usage

DEFAULT_DB_PATH = Path.home() / '.deepgym' / 'console.db'

TRACE_ID = "CASE WHEN json_valid(trace) THEN json_extract(trace, '$.trace_id') END"
"""The trace id of an episode recorded from a trace, as SQL; NULL for a trace column that
isn't valid JSON, so one corrupt row never fails a query or the index below."""

TRACE_KEY = f'lower({TRACE_ID})'
""":data:`TRACE_ID` ignoring case, which the ``episodes_trace_id`` index holds: a lookup
by trace id compares this exact expression (``episode_store.select_held_traces``), so
SQLite finds the copies through the index, and a case collision shows."""

JOB_TOKEN_COLUMNS = tuple(Usage.model_fields)
"""The token columns of ``job_episodes``: one per :class:`~deepgym.traces.Usage` field, named
as it. The table below and every query of the job store are built from this one list, so a
field added to ``Usage`` is stored, read and totalled with no other change."""

_EPISODE_TOTALS = (
    'steps INTEGER',
    *(f'{name} INTEGER' for name in JOB_TOKEN_COLUMNS),
    'cost_usd REAL',
    'usage_complete INTEGER',
)
"""Columns of ``job_episodes`` that hold what the episode's trace counted
(``JobStore.record_totals``). :func:`init_db` adds each one that is missing, to a new
database and an older one alike, so they are listed once."""

_JOB_LIMITS_AND_PRICES = ('max_turns INTEGER', 'max_cost_usd REAL', 'prices TEXT')
"""Columns of ``jobs`` that hold the limits a job sets and the prices of its model.
:func:`_add_missing_columns` adds them to a new database and an older one alike, so they
are listed once, here."""

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    group_id TEXT NOT NULL,
    environment TEXT NOT NULL,
    mode TEXT NOT NULL,
    provider TEXT NOT NULL,
    reference INTEGER NOT NULL,
    solution TEXT NOT NULL,
    status TEXT NOT NULL,
    score REAL,
    passed INTEGER,
    error_type TEXT,
    error TEXT,
    duration_ms REAL,
    result TEXT,
    created_at TEXT NOT NULL,
    finished_at TEXT,
    environment_sha256 TEXT
);
CREATE INDEX IF NOT EXISTS runs_created_at ON runs (created_at);
CREATE TABLE IF NOT EXISTS episodes (
    id TEXT PRIMARY KEY,
    environment TEXT NOT NULL,
    steps INTEGER NOT NULL,
    total_reward REAL NOT NULL,
    score REAL,
    passed INTEGER,
    frames TEXT NOT NULL,
    result TEXT,
    created_at TEXT NOT NULL,
    trace TEXT,
    has_verdict INTEGER,
    error_type TEXT,
    -- Whether a step verifier graded the steps; NULL when the episode doesn't say. total_reward
    -- holds the sum as recorded, which for a 0 here is a sum of placeholders, not a reward.
    step_verified INTEGER
);
CREATE INDEX IF NOT EXISTS episodes_created_at ON episodes (created_at);
CREATE TABLE IF NOT EXISTS screenshots (
    episode_id TEXT NOT NULL,
    frame INTEGER NOT NULL,
    png BLOB NOT NULL,
    PRIMARY KEY (episode_id, frame)
);
CREATE TABLE IF NOT EXISTS tasksets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL,
    environments TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS tasksets_updated_at ON tasksets (updated_at);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    environments TEXT NOT NULL,
    agent TEXT NOT NULL,
    model TEXT NOT NULL,
    repeats INTEGER NOT NULL,
    mode TEXT NOT NULL,
    provider TEXT NOT NULL,
    max_seconds REAL,
    created_at TEXT NOT NULL,
    cancelled_at TEXT
);  -- and the _JOB_LIMITS_AND_PRICES columns, which init_db adds
CREATE INDEX IF NOT EXISTS jobs_created_at ON jobs (created_at);
CREATE TABLE IF NOT EXISTS job_episodes (
    job_id TEXT NOT NULL,
    environment TEXT NOT NULL,
    repeat INTEGER NOT NULL,
    status TEXT NOT NULL,
    trace_id TEXT,
    termination TEXT,
    score REAL,
    passed INTEGER,
    error_type TEXT,
    error TEXT,
    duration_ms REAL,
    started_at TEXT,
    finished_at TEXT,
    PRIMARY KEY (job_id, environment, repeat)
);  -- and the _EPISODE_TOTALS columns, which init_db adds
CREATE INDEX IF NOT EXISTS job_episodes_trace_id ON job_episodes (trace_id);
CREATE TABLE IF NOT EXISTS labels (
    seq INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    type TEXT NOT NULL,
    target_kind TEXT NOT NULL,
    target_id TEXT NOT NULL,
    step INTEGER,
    name TEXT,
    source TEXT NOT NULL,
    author TEXT NOT NULL,
    blind INTEGER,
    rubric_version TEXT,
    rubric_sha256 TEXT,
    group_id TEXT,
    supersedes TEXT,
    created_at TEXT NOT NULL,
    record TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS labels_target ON labels (target_kind, target_id);
-- A label is superseded at most once, so its corrections never fork.
CREATE UNIQUE INDEX IF NOT EXISTS labels_supersedes ON labels (supersedes);
CREATE TABLE IF NOT EXISTS queues (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT,
    instructions TEXT,
    label_names TEXT NOT NULL,
    overlap INTEGER NOT NULL,
    blind INTEGER NOT NULL,
    reservation_seconds INTEGER NOT NULL,
    reviewers TEXT NOT NULL,
    closed INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    reveal TEXT NOT NULL DEFAULT 'after_submit'
);
CREATE TABLE IF NOT EXISTS queue_items (
    id TEXT PRIMARY KEY,
    queue_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    target TEXT NOT NULL,
    -- The recording the target is on: an episode recorded from a trace is on that trace.
    recording_kind TEXT NOT NULL,
    recording_id TEXT NOT NULL,
    context TEXT,
    created_at TEXT NOT NULL,
    UNIQUE (queue_id, target),
    UNIQUE (queue_id, position)
);
CREATE INDEX IF NOT EXISTS queue_items_recording ON queue_items (recording_kind, recording_id);
CREATE TABLE IF NOT EXISTS queue_assignments (
    id TEXT PRIMARY KEY,
    queue_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    status TEXT NOT NULL,
    reserved_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS queue_assignments_item ON queue_assignments (item_id, status);
CREATE INDEX IF NOT EXISTS queue_assignments_queue ON queue_assignments (queue_id, status);
-- A reviewer reviews an item at most once, and holds one reservation per queue at a time.
CREATE UNIQUE INDEX IF NOT EXISTS queue_assignments_review ON queue_assignments (item_id, reviewer)
    WHERE status IN ('reserved', 'submitted');
CREATE UNIQUE INDEX IF NOT EXISTS queue_assignments_held ON queue_assignments (queue_id, reviewer)
    WHERE status = 'reserved';
-- When a queue response first showed a reviewer someone else's label on a recording.
CREATE TABLE IF NOT EXISTS queue_exposures (
    reviewer TEXT NOT NULL,
    recording_kind TEXT NOT NULL,
    recording_id TEXT NOT NULL,
    shown_at TEXT NOT NULL,
    PRIMARY KEY (reviewer, recording_kind, recording_id)
);
"""


def init_db(path: str | Path) -> None:
    """Create the console tables in *path* if they don't exist yet."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with connect(path) as conn:
        conn.execute('PRAGMA journal_mode=WAL')
        conn.executescript(_SCHEMA)
        # Older databases lack the newer columns. Holding the write lock makes
        # check-then-add atomic when two processes open an old database at once.
        conn.execute('BEGIN IMMEDIATE')
        if 'environment_sha256' not in table_columns(conn, 'runs'):
            _add_hash_column(conn)
        columns = table_columns(conn, 'episodes')
        if 'trace' not in columns:
            conn.execute('ALTER TABLE episodes ADD COLUMN trace TEXT')
        if 'has_verdict' not in columns:
            _add_verdict_columns(conn)
        if 'step_verified' not in columns:
            _add_step_verified_column(conn)
        if 'reveal' not in table_columns(conn, 'queues'):
            conn.execute(
                "ALTER TABLE queues ADD COLUMN reveal TEXT NOT NULL DEFAULT 'after_submit'"
            )
        _add_missing_columns(conn, 'job_episodes', _EPISODE_TOTALS)
        _add_missing_columns(conn, 'jobs', _JOB_LIMITS_AND_PRICES)
        # After the migrations: an older episodes table may only now have its trace column.
        conn.execute(f'CREATE INDEX IF NOT EXISTS episodes_trace_id ON episodes ({TRACE_KEY})')


def table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    """Return the column names of *table* (a name from this module, never user input); none
    when there is no such table."""
    return {row['name'] for row in conn.execute(f'PRAGMA table_info({table})')}


def _add_missing_columns(conn: sqlite3.Connection, table: str, columns: Sequence[str]) -> None:
    """Add each of *columns* (``name TYPE``, from this module) that *table* lacks."""
    present = table_columns(conn, table)
    for column in columns:
        if column.split()[0] not in present:
            conn.execute(f'ALTER TABLE {table} ADD COLUMN {column}')


def _add_hash_column(conn: sqlite3.Connection) -> None:
    """Add the runs' environment_sha256, and store each older run's verdict as runs do now.

    A run stored before it may keep a 0 score for a result without a verdict, or a score
    on a run that failed: each stored result's verdict is stored again (see
    :func:`_stored_verdict`), and a failed run keeps no score or pass.
    """
    conn.execute('ALTER TABLE runs ADD COLUMN environment_sha256 TEXT')
    rows = conn.execute('SELECT id, result FROM runs WHERE result IS NOT NULL').fetchall()
    conn.executemany(
        'UPDATE runs SET score = ?, passed = ?, error_type = ? WHERE id = ?',
        [(*_stored_verdict(row['result']), row['id']) for row in rows],
    )
    conn.execute("UPDATE runs SET score = NULL, passed = NULL WHERE status = 'failed'")


def _stored_verdict(raw: str) -> tuple[float | None, bool | None, str | None]:
    """Return :func:`verdict_columns` for a stored result's JSON, read field by field.

    Old rows aren't validated as a whole :class:`RunResult`, so one that no longer parses
    can't stop the console opening. A row that isn't a JSON object, or lacks a numeric
    score or a boolean pass, has no verdict.
    """
    try:
        data = json.loads(raw)
    except ValueError:
        data = None
    if not isinstance(data, dict):
        return _columns_of(None, None, judged=False, error_type=None)
    score, passed, error_type = data.get('score'), data.get('passed'), data.get('error_type')
    error_type = error_type if isinstance(error_type, str) else None
    judged = (
        is_verdict(data.get('exit_code'), error_type)
        and isinstance(score, (int, float))
        and isinstance(passed, bool)
    )
    return _columns_of(score, passed, judged=judged, error_type=error_type)


def _add_verdict_columns(conn: sqlite3.Connection) -> None:
    """Add the episodes' has_verdict and error_type, filled in from each stored result.

    Episodes stored before them kept a result without a verdict as a 0 score; that
    score and pass are cleared, as :func:`verdict_columns` stores them now.
    """
    conn.execute('ALTER TABLE episodes ADD COLUMN has_verdict INTEGER')
    conn.execute('ALTER TABLE episodes ADD COLUMN error_type TEXT')
    rows = conn.execute('SELECT id, result FROM episodes WHERE result IS NOT NULL').fetchall()
    results = [(row['id'], RunResult.model_validate_json(row['result'])) for row in rows]
    conn.executemany(
        'UPDATE episodes SET score = ?, passed = ?, error_type = ?, has_verdict = ? WHERE id = ?',
        [
            (*verdict_columns(result), result.has_verdict, episode_id)
            for episode_id, result in results
        ],
    )


def _add_step_verified_column(conn: sqlite3.Connection) -> None:
    """Add the episodes' step_verified, filled in from each stored trace that reads.

    An episode stored before it has only its total reward as recorded, which is 0.0 for a
    trace no step verifier graded. One stored without a trace, or with a trace that doesn't
    read, is left unsaid: nothing tells whether a step verifier graded it. As on the trace
    routes, a trace SQLite's ``json_valid`` refuses doesn't read, even where pydantic would
    parse it.
    """
    conn.execute('ALTER TABLE episodes ADD COLUMN step_verified INTEGER')
    verified: list[tuple[bool, str]] = []
    # Read a row at a time: a stored trace holds its screenshots.
    for row in conn.execute('SELECT id, trace FROM episodes WHERE json_valid(trace)'):
        trace = parsed_trace(row['trace'])
        if trace is not None:
            verified.append((trace.step_verified, row['id']))
    conn.executemany('UPDATE episodes SET step_verified = ? WHERE id = ?', verified)


def parsed_trace(text: str) -> Trace | None:
    """Return the trace *text* holds, or None if it doesn't read as one."""
    try:
        return Trace.model_validate_json(text)
    except ValidationError:
        return None


def verdict_columns(result: RunResult) -> tuple[float | None, bool | None, str | None]:
    """Return the score, passed and error_type to store for *result*.

    A result without a verdict (``RunResult.has_verdict`` False) keeps no score or pass,
    and always has an error type: its own, else ``'verifier_error'``.
    """
    return _columns_of(
        result.score, result.passed, judged=result.has_verdict, error_type=result.error_type
    )


def _columns_of(
    score: float | None, passed: bool | None, *, judged: bool, error_type: str | None
) -> tuple[float | None, bool | None, str | None]:
    """Score, passed and error_type to store; see :func:`verdict_columns`."""
    return (
        score if judged else None,
        passed if judged else None,
        error_type or (None if judged else 'verifier_error'),
    )


@contextmanager
def connect(path: str | Path) -> Iterator[sqlite3.Connection]:
    """Open *path*, commit on success (roll back on error), and always close.

    One connection per call keeps the store safe to use from the run thread pool.
    """
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


@contextmanager
def connect_read_only(path: str | Path) -> Iterator[sqlite3.Connection]:
    """Open the existing database at *path* read-only, never creating or migrating it, and
    always close it.

    Reading a WAL database (the console's) needs its ``-shm`` file, which SQLite can't
    create in a folder this process can't write. With no ``-wal`` content there is nothing
    uncommitted to miss, so the file is then opened as immutable.

    Raises:
        sqlite3.OperationalError: If it can't be read, such as a WAL database with
            uncommitted ``-wal`` content in a folder this process can't write.
    """
    path = Path(path)
    uri = path.resolve().as_uri()
    conn = _open(f'{uri}?mode=ro')
    try:
        conn.execute('PRAGMA schema_version')
    except sqlite3.OperationalError:
        conn.close()
        wal = path.with_name(f'{path.name}-wal')
        if wal.exists() and wal.stat().st_size:
            raise
        conn = _open(f'{uri}?immutable=1')
    try:
        yield conn
    finally:
        conn.close()


def _open(uri: str) -> sqlite3.Connection:
    conn = sqlite3.connect(uri, uri=True, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def utc_now() -> str:
    """Return the current UTC time as an ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()


def iso_utc(moment: datetime) -> str:
    """Return *moment* as fixed-width UTC ISO 8601, so stored times compare as strings."""
    return moment.astimezone(timezone.utc).isoformat(timespec='microseconds')
