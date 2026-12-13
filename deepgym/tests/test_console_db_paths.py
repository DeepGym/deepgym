"""A console database path may be given as a str as well as a Path."""

from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym.console.db import connect
from deepgym.console.episode_store import (
    EpisodeStore,
    read_held_traces,
    read_trace_ids,
    read_traces,
    record_episode,
)
from deepgym.console.job_store import JobStore
from deepgym.console.label_store import LabelStore
from deepgym.console.queue_store import QueueStore
from deepgym.console.run_store import RunStore
from deepgym.console.taskset_store import TaskSetStore
from tests.trace_samples import graded_trace


def test_record_and_read_episodes_through_a_str_path(tmp_path: Path) -> None:
    db = tmp_path / 'new' / 'console.db'
    episode_id = record_episode(graded_trace(), db_path=str(db))

    assert read_trace_ids(str(db)) == read_trace_ids(db) == {episode_id: 'trace0001'}
    assert read_traces(str(db)) == read_traces(db)
    assert read_held_traces(str(db)) == read_held_traces(db)
    assert [trace.trace_id for trace in read_held_traces(db).traces] == ['trace0001']


def test_reads_a_str_path_in_a_folder_it_cannot_write(tmp_path: Path) -> None:
    folder = tmp_path / 'readonly'
    db = folder / 'console.db'
    episode_id = record_episode(graded_trace(), db_path=db)
    folder.chmod(0o555)
    try:
        assert read_trace_ids(str(db)) == {episode_id: 'trace0001'}
    finally:
        folder.chmod(0o755)


@pytest.mark.parametrize(
    'store', [EpisodeStore, JobStore, LabelStore, QueueStore, RunStore, TaskSetStore]
)
def test_each_store_makes_the_same_database_from_a_str_path(
    tmp_path: Path, store: Callable[[str | Path], object]
) -> None:
    from_str, from_path = tmp_path / 'str' / 'console.db', tmp_path / 'path' / 'console.db'
    store(str(from_str))
    store(from_path)

    assert _schema(from_str) == _schema(from_path)


def _schema(db: Path) -> list[tuple[str, str | None]]:
    with connect(db) as conn:
        rows = conn.execute('SELECT name, sql FROM sqlite_master ORDER BY name').fetchall()
    return [(row['name'], row['sql']) for row in rows]
