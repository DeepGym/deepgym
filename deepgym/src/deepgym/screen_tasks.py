"""Resolve a screen's complete task population before any attempts start."""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from pathlib import Path

from deepgym import registry
from deepgym.harbor.loader import dataset_root, task_dirs
from deepgym.models import Environment, MultiTurnEnvironment


def _raise_walk_error(error: OSError) -> None:
    raise error


def _folder_tasks(root: Path) -> Iterator[Path]:
    """Stop at each task root: files inside a task can themselves be example tasks."""
    for here, children, files in os.walk(root, onerror=_raise_walk_error):
        folder = Path(here)
        if {'task.md', 'task.toml', 'verifier.py'}.intersection(files):
            yield folder
            children.clear()
            continue
        children[:] = sorted(child for child in children if child != '.git')
        # Registered datasets may contain symlinks to individual task directories.
        for child in children:
            link = folder / child
            if link.is_symlink() and any((link / f).is_file() for f in ('task.md', 'task.toml')):
                yield link


def resolve_screen_tasks(
    targets: Sequence[str] = (), *, suite: str | None = None, harbor: str | None = None
) -> dict[str, Environment | MultiTurnEnvironment]:
    """Return tasks by reusable registered name or resolved local task directory.

    Targets may be registered tasks, registered dataset names or local folders.
    A suite uses the registry's usual type, difficulty and family selection.
    A Harbor source accepts the same local folders, git URLs and dataset IDs as
    the Harbor importer. Any unresolved member or duplicate fails the whole screen.
    """
    tasks: dict[str, Environment | MultiTurnEnvironment] = {}
    folders: set[Path] = set()

    def add(folder: Path, label: str, entry: dict | None = None) -> None:
        resolved = folder.resolve()
        if resolved in folders or label in tasks:
            raise ValueError(f'Duplicate screen task {label!r} ({resolved})')
        if '\n' in label or '\r' in label:
            raise ValueError(f'Screen task name contains a newline: {label!r}')
        env = registry._load_env_from_dir(folder, metadata=entry)
        if isinstance(env, MultiTurnEnvironment):
            env = env.model_copy(update={'max_steps': None})
        tasks[label] = env
        folders.add(resolved)

    def add_entries(entries: Sequence[dict]) -> None:
        for entry in entries:
            label = registry.entry_label(entry)
            folder = registry._find_env_dir(entry['path'])
            if folder is None:
                raise ValueError(f'Registered screen task {label!r} is missing its directory')
            add(folder, label, entry)

    if suite is not None:
        add_entries(registry.suite_entries(suite))
    if harbor is not None:
        dirs = task_dirs(dataset_root(harbor))
        if not dirs:
            raise ValueError(f'No Harbor tasks in {harbor!r}')
        for folder in dirs:
            add(folder, str(folder.resolve()))
    entries = None
    for target in targets:
        path = Path(target).expanduser()
        if path.is_dir():
            before = len(tasks)
            for folder in _folder_tasks(path.resolve()):
                add(folder, str(folder.resolve()))
            if len(tasks) == before:
                raise ValueError(f'No screen tasks in {path}')
            continue
        if entries is None:
            entries = registry.list_environments()
        members = [
            entry for entry in entries if str(entry.get('benchmark', '')).lower() == target.lower()
        ]
        if members:
            add_entries(members)
            continue
        found = registry._resolve(target)
        if found is None:
            raise ValueError(
                f'{target!r} needs concrete task instances; pass a task folder or dataset'
            )
        folder, entry = found
        add(folder, registry.entry_label(entry) if entry else target, entry)
    if not tasks:
        raise ValueError('Choose at least one task, suite or Harbor dataset to screen')
    return tasks
