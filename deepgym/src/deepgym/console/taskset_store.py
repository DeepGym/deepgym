"""Persist task sets: named, ordered groups of environments."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from uuid import uuid4

from deepgym.console.db import connect, init_db, utc_now
from deepgym.console.schemas import TaskSet, TaskSetCreate, TaskSetUpdate


class TaskSetStore:
    """Task sets table of the console database."""

    def __init__(self, path: str | Path) -> None:
        self._path = path
        init_db(path)

    def create(self, body: TaskSetCreate) -> TaskSet:
        """Store a new task set and return it."""
        now = utc_now()
        taskset = TaskSet(id=uuid4().hex[:12], **body.model_dump(), created_at=now, updated_at=now)
        with connect(self._path) as conn:
            conn.execute(
                'INSERT INTO tasksets (id, name, description, environments, created_at, '
                'updated_at) VALUES (?, ?, ?, ?, ?, ?)',
                (taskset.id, taskset.name, taskset.description,
                 json.dumps(taskset.environments), now, now),
            )  # fmt: skip
        return taskset

    def page(self, offset: int, limit: int | None) -> tuple[list[TaskSet], int]:
        """Return one page of task sets, most recently updated first, and how many there are.

        Args:
            offset: How many of the most recently updated task sets to skip.
            limit: Most task sets to return; None returns every one after *offset*.
        """
        with connect(self._path) as conn:
            total = conn.execute('SELECT COUNT(*) FROM tasksets').fetchone()[0]
            rows = conn.execute(
                'SELECT * FROM tasksets ORDER BY updated_at DESC, rowid DESC LIMIT ? OFFSET ?',
                (-1 if limit is None else limit, offset),  # SQLite: LIMIT -1 is none
            ).fetchall()
        return [_taskset(row) for row in rows], total

    def get(self, taskset_id: str) -> TaskSet | None:
        """Return one task set, or None if unknown."""
        with connect(self._path) as conn:
            row = conn.execute('SELECT * FROM tasksets WHERE id = ?', (taskset_id,)).fetchone()
        return None if row is None else _taskset(row)

    def update(self, taskset_id: str, body: TaskSetUpdate) -> TaskSet | None:
        """Change the fields *body* gives (not None) and return the task set, or None if unknown."""
        changes = body.model_dump(exclude_none=True)
        if 'environments' in changes:
            changes['environments'] = json.dumps(changes['environments'])
        if changes:
            changes['updated_at'] = utc_now()
            # Column names come from TaskSetUpdate's fields; values are bound parameters.
            columns = ', '.join(f'{column} = ?' for column in changes)
            with connect(self._path) as conn:
                conn.execute(
                    f'UPDATE tasksets SET {columns} WHERE id = ?', (*changes.values(), taskset_id)
                )
        return self.get(taskset_id)

    def delete(self, taskset_id: str) -> bool:
        """Delete a task set; return whether it existed."""
        with connect(self._path) as conn:
            cursor = conn.execute('DELETE FROM tasksets WHERE id = ?', (taskset_id,))
            return cursor.rowcount > 0


def _taskset(row: sqlite3.Row) -> TaskSet:
    """Build a task set from its row."""
    return TaskSet.model_validate({**dict(row), 'environments': json.loads(row['environments'])})
