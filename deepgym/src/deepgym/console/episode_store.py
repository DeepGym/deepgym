"""Persist recorded episodes for replay; screenshots are stored apart as PNG bytes.

An episode recorded from a :class:`Trace` also keeps the whole trace, for
``deepgym traces export`` and for the episode's own detail.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Sequence
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from deepgym.console.db import (
    DEFAULT_DB_PATH,
    TRACE_KEY,
    connect,
    connect_read_only,
    init_db,
    parsed_trace,
    table_columns,
    utc_now,
    verdict_columns,
)
from deepgym.console.schemas import (
    EpisodeDetail,
    EpisodePage,
    EpisodeSummary,
    EpisodeVerdict,
    Frame,
    TraceConflict,
)
from deepgym.console.shown import SHOWN_ERROR_SQL
from deepgym.models import RunResult, Trajectory, decode_screenshot
from deepgym.traces import Trace, merge_copies, redact_trace
from deepgym.traces.redacted import redact_trajectory

# The total reward of an episode no step verifier graded is the sum of placeholder 0s the
# session wrote for its steps: it is stored as recorded and read as none.
_SUMMARY_COLUMNS = (
    'id, environment, steps, '
    'CASE WHEN step_verified = 0 THEN NULL ELSE total_reward END AS total_reward, '
    'score, passed, has_verdict, error_type, created_at'
)
# An episode the UI shows (:func:`deepgym.console.shown.ui_shows`).
_SHOWN = f'has_verdict = 1 AND {SHOWN_ERROR_SQL}'
_VERDICT_WHERE: dict[EpisodeVerdict, str] = {
    'passed': 'has_verdict = 1 AND passed = 1',
    'failed': 'has_verdict = 1 AND passed = 0',
    'no_verdict': 'has_verdict = 0',
    'unscored': 'has_verdict IS NULL',
}
# The rows whose stored trace's id is the one given ignoring case, so a case collision
# shows. TRACE_KEY keeps json_extract off rows that aren't JSON, which would fail the
# query, and is what the episodes_trace_id index holds, so this is an index search.
_COPIES_OF = (
    f'SELECT id, trace, 1 AS valid FROM episodes WHERE {TRACE_KEY} = lower(?) ORDER BY rowid'
)


class HeldTraces(BaseModel):
    """The traces the console holds, one copy each, and the stored traces that don't read
    as one."""

    model_config = ConfigDict(frozen=True)

    traces: tuple[Trace, ...]
    """One copy of each trace, the one that got furthest
    (:func:`~deepgym.traces.merge_copies`), in the order first stored."""
    episodes: dict[str, tuple[str, ...]]
    """The episodes holding each kept trace's copies, by trace id."""
    untraced: int
    """Episodes recorded without a trace."""
    conflicts: tuple[TraceConflict, ...]
    unreadable: tuple[str, ...]
    """Episodes whose stored trace doesn't read as a trace."""


class EpisodeStore:
    """Episodes and screenshots tables of the console database."""

    def __init__(self, path: str | Path) -> None:
        self._path = path
        init_db(path)

    def add(
        self,
        trajectory: Trajectory | Trace,
        result: RunResult | None = None,
        *,
        environment: str = '',
    ) -> EpisodeSummary:
        """Store an episode given as :func:`record_episode` takes it, redacted before anything
        is written, so a redaction that fails stores nothing.

        A trajectory and *result* are redacted as a trace's observation and result events
        are, starting from what its CLI runs hid (``redact_trajectory``); a trace as a trace
        file holds it (``redact_trace``), which is kept and gives the frames and the result.

        Its screenshots are decoded and kept per frame. A trace no step verifier graded
        keeps no step rewards, and neither does a trajectory that says none graded it
        (``step_verified`` False): those 0s are placeholders, not rewards. Their sum is no
        total reward either.

        Raises:
            ValueError: If *result* is given with a trace, or redacting or storing the episode
                fails (a text holding a lone surrogate, say). Nothing is stored then.
            binascii.Error: If an observation's screenshot isn't valid base64.
        """
        trace = None
        if isinstance(trajectory, Trace):
            if result is not None:
                raise ValueError('A trace carries its own result; pass the trace alone')
            trace = redact_trace(trajectory)
            environment = environment or trace.provenance.env.name or ''
            trajectory, result = trace.to_trajectory(), trace.result
        else:
            trajectory, result = redact_trajectory(trajectory, result)
        frames, screenshots = split_frames(trajectory)
        frames = _with_step_rewards(frames, trace)
        score, passed, error_type = (
            (None, None, None) if result is None else verdict_columns(result)
        )
        summary = EpisodeSummary(
            id=uuid4().hex[:12],
            environment=environment,
            steps=len(trajectory.steps),
            total_reward=None if trajectory.step_verified is False else trajectory.total_reward,
            score=score,
            passed=passed,
            has_verdict=None if result is None else result.has_verdict,
            error_type=error_type,
            created_at=utc_now(),
        )
        with connect(self._path) as conn:
            conn.execute(
                'INSERT INTO episodes (id, environment, steps, total_reward, score, passed, '
                'has_verdict, error_type, frames, result, created_at, trace, step_verified) '
                'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                (summary.id, summary.environment, summary.steps, trajectory.total_reward,
                 summary.score, summary.passed, summary.has_verdict, summary.error_type,
                 json.dumps([frame.model_dump(mode='json') for frame in frames]),
                 None if result is None else result.model_dump_json(), summary.created_at,
                 None if trace is None else trace.model_dump_json(), trajectory.step_verified),
            )  # fmt: skip
            conn.executemany(
                'INSERT INTO screenshots (episode_id, frame, png) VALUES (?, ?, ?)',
                [(summary.id, index, png) for index, png in screenshots.items()],
            )
        return summary

    def page(
        self,
        environment: str | None,
        verdict: EpisodeVerdict | None,
        offset: int,
        limit: int | None,
    ) -> EpisodePage:
        """Return one page of the episodes the UI shows, newest first, and how many there
        are in all.

        Args:
            environment: Only this environment's episodes, if given.
            verdict: Only episodes with this verdict, if given.
            offset: How many of the newest episodes to skip.
            limit: Most episodes to return; None returns every one after *offset*.

        Returns:
            The page, with the total count of matching episodes and every environment
            that has episodes shown.
        """
        clauses = [_SHOWN, *([_VERDICT_WHERE[verdict]] if verdict else [])]
        params: tuple[str, ...] = ()
        if environment:
            clauses.append('environment = ?')
            params = (environment,)
        where = f'WHERE {" AND ".join(clauses)}'
        with connect(self._path) as conn:
            total = conn.execute(f'SELECT COUNT(*) FROM episodes {where}', params).fetchone()[0]
            rows = conn.execute(
                f'SELECT {_SUMMARY_COLUMNS} FROM episodes {where} '
                'ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?',
                (*params, -1 if limit is None else limit, offset),  # SQLite: LIMIT -1 is none
            ).fetchall()
            environments = conn.execute(
                f"SELECT DISTINCT environment FROM episodes WHERE environment != '' AND {_SHOWN} "
                'ORDER BY environment'
            ).fetchall()
        return EpisodePage(
            episodes=[EpisodeSummary.model_validate(dict(row)) for row in rows],
            total=total,
            environments=[row['environment'] for row in environments],
        )

    def traces(self) -> tuple[list[Trace], int]:
        """Return the stored traces, and how many episodes were recorded without one."""
        return read_traces(self._path)

    def held_traces(self, trace_id: str | None = None) -> HeldTraces:
        """Return :func:`read_held_traces` of this database."""
        return read_held_traces(self._path, trace_id)

    def environments_of(self, held: HeldTraces) -> dict[str, str]:
        """Return the environment name given to the last episode recorded from each trace of
        *held* that has one, by trace id."""
        with connect(self._path) as conn:
            rows = conn.execute("SELECT id, environment FROM episodes WHERE environment != ''")
            names = {row['id']: row['environment'] for row in rows}
        given = {
            trace_id: [names[episode_id] for episode_id in episodes if episode_id in names]
            for trace_id, episodes in held.episodes.items()
        }
        return {trace_id: found[-1] for trace_id, found in given.items() if found}

    def get(self, episode_id: str) -> EpisodeDetail | None:
        """Return one episode with its frames, its result and the trace it was recorded from,
        or None if unknown.

        The trace is the copy stored with the episode, its screenshots included. It is None
        for an episode recorded from a bare trajectory, and for one whose stored trace
        doesn't read as a trace, one SQLite's ``json_valid`` refuses included: no trace
        route serves that one either.

        The frames of an episode recorded from a trace hold that trace's step rewards, read
        from the trace stored with it. An older deepgym stored placeholder 0s there instead,
        for a trace no step verifier graded or one imported without its step verifier's
        fingerprint; those are not returned.
        """
        with connect(self._path) as conn:
            row = conn.execute(
                f'SELECT {_SUMMARY_COLUMNS}, frames, result, trace, json_valid(trace) AS valid '
                'FROM episodes WHERE id = ?',
                (episode_id,),
            ).fetchone()
        if row is None:
            return None
        data = dict(row)
        frames = [Frame.model_validate(frame) for frame in json.loads(data['frames'])]
        # ponytail: reads and parses the whole stored trace, its screenshots included, each
        # time a traced episode is opened; keep a copy without them in its own column if
        # replays get slow.
        data['trace'] = parsed_trace(data['trace']) if data.pop('valid') else None
        data['frames'] = _with_step_rewards(frames, data['trace'])
        data['result'] = json.loads(data['result']) if data['result'] else None
        return EpisodeDetail.model_validate(data)

    def screenshot(self, episode_id: str, frame: int) -> bytes | None:
        """Return the PNG shown at *frame* of an episode the UI shows, or None if that frame
        had no screenshot or the UI doesn't show the episode."""
        with connect(self._path) as conn:
            shown = conn.execute(f'SELECT 1 FROM episodes WHERE id = ? AND {_SHOWN}', (episode_id,))
            return None if shown.fetchone() is None else select_screenshot(conn, episode_id, frame)


def select_screenshot(conn: sqlite3.Connection, episode_id: str, frame: int) -> bytes | None:
    """Return the PNG an episode showed at *frame*, read in *conn*; None if it had none."""
    row = conn.execute(
        'SELECT png FROM screenshots WHERE episode_id = ? AND frame = ?', (episode_id, frame)
    ).fetchone()
    return None if row is None else row['png']


def read_traces(path: str | Path) -> tuple[list[Trace], int]:
    """Return the traces stored in the console database at *path*, in the order stored,
    and how many episodes were recorded without one.

    *path* is opened read-only, so it is never created or migrated; in a database from
    before episodes kept their trace, every episode is one without.
    """
    with connect_read_only(path) as conn:
        columns = table_columns(conn, 'episodes')
        if not columns:
            return [], 0
        if 'trace' not in columns:
            return [], conn.execute('SELECT COUNT(*) FROM episodes').fetchone()[0]
        rows = conn.execute('SELECT trace FROM episodes ORDER BY rowid').fetchall()
    traces = [Trace.model_validate_json(row['trace']) for row in rows if row['trace']]
    return traces, len(rows) - len(traces)


def read_held_traces(path: str | Path, trace_id: str | None = None) -> HeldTraces:
    """Return the traces stored in the console database at *path*, one copy of each, and
    what doesn't read as one trace: copies that disagree, ids that differ only in case
    (both left out as conflicts), and stored traces that don't parse (left out as
    unreadable). Nothing raises for one bad trace.

    *path* is opened read-only, so it is never created or migrated.

    Args:
        path: The console database, a ``str`` or ``Path``.
        trace_id: Read only the copies of this trace and of ids differing only in case
            (their ``untraced`` is 0); None reads every stored trace.
    """
    with connect_read_only(path) as conn:
        return select_held_traces(conn, trace_id)


def select_held_traces(conn: sqlite3.Connection, trace_id: str | None = None) -> HeldTraces:
    """Return :func:`read_held_traces` of the database *conn* is open on, read in *conn*,
    so a caller can read a trace by id in the same transaction as its other reads."""
    columns = table_columns(conn, 'episodes')
    if 'trace' not in columns:
        rows = conn.execute('SELECT id, NULL AS trace FROM episodes').fetchall() if columns else []
    elif trace_id is None:
        rows = conn.execute(
            'SELECT id, trace, json_valid(trace) AS valid FROM episodes ORDER BY rowid'
        ).fetchall()
    else:
        rows = conn.execute(_COPIES_OF, (trace_id,)).fetchall()
    stored = [row for row in rows if row['trace'] is not None]
    return _held(stored, untraced=len(rows) - len(stored))


def _held(rows: Sequence[sqlite3.Row], *, untraced: int) -> HeldTraces:
    """Parse each row's trace, merge each trace's copies, and set aside what won't.

    A trace that SQLite's ``json_valid`` refuses (such as one holding ``NaN``) is unreadable
    even where pydantic would parse it, so the one-trace query, which can only select valid
    JSON, agrees with reading them all.
    """
    copies: dict[str, list[tuple[str, Trace]]] = {}
    unreadable: list[str] = []
    for row in rows:
        trace = parsed_trace(row['trace']) if row['valid'] else None
        if trace is None:
            unreadable.append(row['id'])
            continue
        copies.setdefault(trace.trace_id, []).append((row['id'], trace))
    kept: dict[str, Trace] = {}
    conflicts: list[TraceConflict] = []
    for trace_id, held in copies.items():
        episodes = tuple(episode_id for episode_id, _ in held)
        try:
            (kept[trace_id],) = merge_copies([trace for _, trace in held])
        except ValueError as exc:
            conflicts.append(
                TraceConflict(
                    trace_id=trace_id,
                    reason='copies_disagree',
                    episodes=episodes,
                    sources=('console',),
                    detail=str(exc),
                )
            )
    for ids, detail in case_collisions(kept):
        for trace_id in ids:
            del kept[trace_id]
            episodes = tuple(episode_id for episode_id, _ in copies[trace_id])
            conflicts.append(
                TraceConflict(
                    trace_id=trace_id,
                    reason='case_collision',
                    episodes=episodes,
                    sources=('console',),
                    detail=detail,
                )
            )
    return HeldTraces(
        traces=tuple(kept.values()),
        episodes={
            trace_id: tuple(episode_id for episode_id, _ in copies[trace_id]) for trace_id in kept
        },
        untraced=untraced,
        conflicts=tuple(conflicts),
        unreadable=tuple(unreadable),
    )


def case_collisions(trace_ids: Iterable[str]) -> list[tuple[list[str], str]]:
    """Group the ids among *trace_ids* that differ only in case.

    Returns:
        Each group of two or more such ids, in the order given, with the conflict detail
        that names them.
    """
    folded: dict[str, list[str]] = {}
    for trace_id in trace_ids:
        folded.setdefault(trace_id.casefold(), []).append(trace_id)
    return [
        (ids, f'Trace ids {", ".join(ids)} differ only in case, which exports cannot tell apart')
        for ids in folded.values()
        if len(ids) > 1
    ]


def _with_step_rewards(frames: list[Frame], trace: Trace | None) -> list[Frame]:
    """Return *frames* with the step rewards of *trace*, which they replay.

    A trace no step verifier graded has none: its trajectory's 0s are placeholders, not
    rewards. Frames with no trace to go by are returned as they are, and so are frames that
    aren't the trace's trajectory (stored by a deepgym that paired them with its steps
    another way): no step says which reward is whose.
    """
    if trace is None:
        return frames
    if not trace.step_verified:
        return [frame.model_copy(update={'reward': None}) for frame in frames]
    trajectory = trace.to_trajectory()
    if len(frames) != len(trajectory.steps) + (trajectory.final_observation is not None):
        return frames
    # Frame i replays applied step i; the frames past the last reward have none.
    rewards = iter(trajectory.step_rewards)
    return [frame.model_copy(update={'reward': next(rewards, None)}) for frame in frames]


def read_trace_ids(path: str | Path) -> dict[str, str]:
    """Return the trace id of each episode recorded from a trace, by episode id.

    *path* is opened read-only, so it is never created or migrated; a database from before
    episodes kept their trace gives none.
    """
    with connect_read_only(path) as conn:
        if 'trace' not in table_columns(conn, 'episodes'):
            return {}
        rows = conn.execute('SELECT id, trace FROM episodes WHERE trace IS NOT NULL').fetchall()
    return {row['id']: json.loads(row['trace'])['trace_id'] for row in rows}


def split_frames(trajectory: Trajectory) -> tuple[list[Frame], dict[int, bytes]]:
    """Turn a trajectory into replay frames plus each frame's decoded screenshot.

    Frame *i* is the observation the agent acted on at step *i*, that action and its
    reward; the final observation, if any, is one more frame with no action. A trajectory
    that says no step verifier graded it (``step_verified`` False) gives no frame a reward:
    its step rewards are placeholder 0s. One that doesn't say keeps them as recorded.

    Raises:
        binascii.Error: If a screenshot isn't valid base64.
    """
    shown = [*trajectory.steps]
    if trajectory.final_observation is not None:
        shown.append((trajectory.final_observation, None))
    rewards = [] if trajectory.step_verified is False else trajectory.step_rewards
    frames: list[Frame] = []
    screenshots: dict[int, bytes] = {}
    for index, (observation, action) in enumerate(shown):
        if observation.screenshot:
            screenshots[index] = decode_screenshot(observation.screenshot)
        has_reward = action is not None and index < len(rewards)
        frames.append(
            Frame(
                index=index,
                content=observation.content,
                done=observation.done,
                metadata=observation.metadata,
                action=action,
                reward=rewards[index] if has_reward else None,
                has_screenshot=bool(observation.screenshot),
            )
        )
    return frames, screenshots


def record_episode(
    trajectory: Trajectory | Trace,
    result: RunResult | None = None,
    *,
    environment: str = '',
    db_path: str | Path | None = None,
) -> str:
    """Store an episode, redacted (see :meth:`EpisodeStore.add`), so ``deepgym console``
    can replay it.

    Args:
        trajectory: The episode's steps, e.g. from ``dg.run_episode()``, or a whole
            :class:`Trace` (e.g. ``tr.trace``), which is also kept for export.
        result: The final verifier result, if the episode was scored. A trace
            carries its own.
        environment: Environment name shown in the console; defaults to the trace's.
        db_path: Console database, a ``str`` or ``Path``; defaults to ``~/.deepgym/console.db``.

    Returns:
        The new episode's id.

    Raises:
        ValueError: If *result* is given with a trace, or redacting or storing the episode
            fails. Nothing is stored then.

    Example:
        >>> trajectory, result = dg.run_episode(load_environment('todo_list'), agent)
        >>> record_episode(trajectory, result, environment='todo_list')
    """
    store = EpisodeStore(db_path or DEFAULT_DB_PATH)
    return store.add(trajectory, result, environment=environment).id
