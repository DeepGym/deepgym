"""Resolve a screen's complete task population before any attempts start."""

from __future__ import annotations

import os
import runpy
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

from deepgym import registry
from deepgym.harbor.loader import dataset_root, task_dirs
from deepgym.models import Environment, MultiTurnEnvironment


def _raise_walk_error(error: OSError) -> None:
    raise error


def _run_script(path: Path) -> dict[str, object]:
    """Run the Python file *path* as ``python FILE.py`` would, with its folder first on the
    import path, but not as ``__main__``, and return what it defines.

    The neighbours it imports (see :func:`_is_neighbour`) are forgotten afterwards, so that
    another file imports its own of the same names, as a ``python FILE.py`` run of its own
    would.
    """
    folder = path.parent
    loaded = set(sys.modules)
    sys.path.insert(0, str(folder))
    try:
        return runpy.run_path(str(path))
    finally:
        sys.path.remove(str(folder))
        for module in set(sys.modules) - loaded:
            file = getattr(sys.modules[module], '__file__', None)
            if file and _is_neighbour(module, Path(file).absolute(), folder):
                del sys.modules[module]


def _is_neighbour(module: str, file: Path, folder: Path) -> bool:
    """Whether *module*, loaded from *file*, is a module or package beside the files of
    *folder*: its path below *folder*, as imported (a link is not followed out), starts
    with its own top-level name. A library of a virtual environment kept in *folder*, as
    ``uv init`` lays a project out, is not one."""
    if not file.is_relative_to(folder):
        return False
    first = file.relative_to(folder).parts[0]
    return first.partition('.')[0] == module.partition('.')[0]


def _python_env(
    scripts: dict[Path, dict[str, object]], path: Path, name: str
) -> Environment | MultiTurnEnvironment:
    """Return the environment the Python file *path* names *name*, running the file (see
    :func:`_run_script`) the first time *scripts*, what each file run so far defines, lacks
    it.

    Raises:
        ValueError: If *name* is not an environment there.
    """
    if path not in scripts:
        scripts[path] = _run_script(path)
    env = scripts[path].get(name)
    if not isinstance(env, (Environment, MultiTurnEnvironment)):
        raise ValueError(f'{path} defines no environment named {name!r}')
    return env


def _folder_tasks(root: Path) -> Iterator[Path]:
    """Stop at each task root: files inside a task can themselves be example tasks.

    Hidden folders are skipped: ``.git``, and the folder a stopped
    ``deepgym harbor export`` leaves its half-written task in.
    """
    for here, children, files in os.walk(root, onerror=_raise_walk_error):
        folder = Path(here)
        if {'task.md', 'task.toml', 'verifier.py'}.intersection(files):
            yield folder
            children.clear()
            continue
        children[:] = sorted(child for child in children if not child.startswith('.'))
        # Registered datasets may contain symlinks to individual task directories.
        for child in children:
            link = folder / child
            if link.is_symlink() and any((link / f).is_file() for f in ('task.md', 'task.toml')):
                yield link


def resolve_screen_tasks(
    targets: Sequence[str] = (), *, suite: str | None = None, harbor: str | None = None
) -> dict[str, Environment | MultiTurnEnvironment]:
    """Return tasks by registered name, resolved local task directory or ``FILE.py:NAME``.

    Targets may be registered tasks, registered dataset names, local folders, or
    ``FILE.py:NAME``: the environment named NAME in a Python file, which is run to get it.
    A suite uses the registry's usual type, difficulty and family selection.
    A Harbor source accepts the same local folders, git URLs and dataset IDs as
    the Harbor importer. Any unresolved member or duplicate fails the whole screen.
    """
    tasks: dict[str, Environment | MultiTurnEnvironment] = {}
    sources: set[Path | str] = set()  # resolved folders, and FILE.py:NAME labels
    scripts: dict[Path, dict[str, object]] = {}

    def add(
        source: Path | str, label: str, load: Callable[[], Environment | MultiTurnEnvironment]
    ) -> None:
        if source in sources or label in tasks:
            raise ValueError(f'Duplicate screen task {label!r} ({source})')
        if '\n' in label or '\r' in label:
            raise ValueError(f'Screen task name contains a newline: {label!r}')
        env = load()
        if isinstance(env, MultiTurnEnvironment):
            env = env.model_copy(update={'max_steps': None})
        tasks[label] = env
        sources.add(source)

    def add_folder(folder: Path, label: str, entry: dict | None = None) -> None:
        add(folder.resolve(), label, lambda: registry._load_env_from_dir(folder, metadata=entry))

    def add_entries(entries: Sequence[dict]) -> None:
        for entry in entries:
            label = registry.entry_label(entry)
            folder = registry._find_env_dir(entry['path'])
            if folder is None:
                raise ValueError(f'Registered screen task {label!r} is missing its directory')
            add_folder(folder, label, entry)

    if suite is not None:
        add_entries(registry.suite_entries(suite))
    if harbor is not None:
        dirs = task_dirs(dataset_root(harbor))
        if not dirs:
            raise ValueError(f'No Harbor tasks in {harbor!r}')
        for folder in dirs:
            add_folder(folder, str(folder.resolve()))
    for target in targets:
        file, colon, name = target.rpartition(':')
        if colon and file.endswith('.py'):
            script = Path(file).expanduser().resolve()
            label = f'{script}:{name}'
            add(label, label, lambda: _python_env(scripts, script, name))
            continue
        path = Path(target).expanduser()
        if path.is_dir():
            before = len(tasks)
            for folder in _folder_tasks(path.resolve()):
                add_folder(folder, str(folder.resolve()))
            if len(tasks) == before:
                registry.refuse_no_gym(path)
                raise ValueError(f'No screen tasks in {path}')
            continue
        members = registry.set_entries(target)
        if members:
            add_entries(members)
            continue
        found = registry._resolve(target)
        if found is None:
            raise ValueError(
                f'{target!r} needs concrete task instances; pass a task folder or dataset'
            )
        folder, entry = found
        add_folder(folder, registry.entry_label(entry) if entry else target, entry)
    if not tasks:
        raise ValueError('Choose at least one task, suite or Harbor dataset to screen')
    return tasks
