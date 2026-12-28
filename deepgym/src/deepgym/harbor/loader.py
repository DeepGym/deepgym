"""Find Harbor tasks in a local folder, a git repository or a Hugging Face dataset.

Remote datasets are shallow-cloned once into ``~/.deepgym/benchmarks/harbor/``, one folder
per URL, and reused only while git confirms the folder is a clone of that URL.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import tempfile
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from deepgym.exceptions import DeepGymError
from deepgym.harbor.task import HarborTask, makers_difficulty

_CLONE_TIMEOUT_S = 1800
_HF_DATASET = re.compile(r'\w[\w.-]*/[\w.-]+')
# Registry metadata of a registered Harbor task: a bash script, run in a terminal.
_REGISTRY_METADATA = {'type': 'tool-use', 'domain': 'terminal', 'tags': ['harbor']}


class TaskCheck(BaseModel):
    """One task folder: the task it holds, or why it isn't a valid task."""

    model_config = ConfigDict(frozen=True)

    folder: Path
    task: HarborTask | None = None
    error: str | None = None


def dataset_root(source: str | Path) -> Path:
    """Return a local folder holding *source*'s tasks.

    Args:
        source: A local folder, a git URL (GitHub, GitLab, or
            ``https://huggingface.co/datasets/org/name``), or ``org/name`` for a Hugging
            Face dataset.

    Raises:
        DeepGymError: If *source* is none of those, cloning it fails, or its cache folder
            isn't a clone of it.
    """
    local = Path(source).expanduser()
    if local.is_dir():
        return local.resolve()
    url = str(source)
    if '://' not in url and not url.startswith('git@'):
        if not _HF_DATASET.fullmatch(url):
            raise DeepGymError(f'{url!r} is not a folder, a git URL or a Hugging Face dataset')
        url = f'https://huggingface.co/datasets/{url}'
    target = _cache_dir() / _cache_name(url)
    if not target.is_dir():
        _clone(url, target)
    if _cloned_from(target) != url:
        raise DeepGymError(f'{target} is not a clone of {url}; delete it to clone again')
    return target


def task_dirs(root: Path) -> list[Path]:
    """Return the task folders (each holds a task.toml) under *root*, sorted by path.

    Hidden folders below *root* are skipped: ``.git``, and the folder a stopped
    ``deepgym harbor export`` leaves its half-written task in.

    Raises:
        DeepGymError: If two task folders share a name, which is what tasks go by.
    """
    tomls = root.rglob('task.toml')
    dirs = sorted(
        {
            toml.parent
            for toml in tomls
            if not any(part.startswith('.') for part in toml.relative_to(root).parts)
        }
    )
    clashes = [name for name, count in Counter(d.name for d in dirs).items() if count > 1]
    if clashes:
        raise DeepGymError(f'Task folders in {root} share names: {sorted(clashes)}')
    return dirs


def load_tasks(source: str | Path, limit: int | None = None) -> list[HarborTask]:
    """Load and validate the tasks in *source* (see :func:`dataset_root`), at most *limit*.

    Raises:
        DeepGymError: If *source* can't be found or cloned, or holds no task.
        ValueError: If a task folder is invalid.
    """
    dirs = task_dirs(dataset_root(source))[:limit]
    if not dirs:
        raise DeepGymError(f'No Harbor tasks (folders with a task.toml) in {source}')
    return [HarborTask.from_dir(task_dir) for task_dir in dirs]


def check_tasks(dirs: Sequence[Path]) -> list[TaskCheck]:
    """Validate each of *dirs* as a Harbor task, in order, keeping why each invalid one fails."""
    checks: list[TaskCheck] = []
    for task_dir in dirs:
        try:
            checks.append(TaskCheck(folder=task_dir, task=HarborTask.from_dir(task_dir)))
        except ValueError as exc:
            checks.append(TaskCheck(folder=task_dir, error=str(exc)))
    return checks


def register_tasks(name: str, dirs: Sequence[Path]) -> Path:
    """Make the Harbor task folders *dirs* loadable as ``<name>/<folder name>``.

    Returns:
        The registry.json path (see :func:`deepgym.registry.register_benchmark`).

    Raises:
        ValueError: If *name* isn't a plain folder name, or names another benchmark.
    """
    from deepgym.registry import register_benchmark

    entries = []
    for task_dir in dirs:
        word = makers_difficulty(task_dir)
        entries.append(_REGISTRY_METADATA | ({'difficulty': word} if word else {}))
    return register_benchmark(name, dirs, entries)


def _cache_dir() -> Path:
    """Where remote datasets are cloned."""
    return Path.home() / '.deepgym' / 'benchmarks' / 'harbor'


def _cache_name(url: str) -> str:
    """The cache folder name for *url*: readable, and keyed by a digest of the whole URL.

    The readable part alone isn't unique: ``host/team_one/task`` and ``host/team/one_task``
    both read ``host_team_one_task``.
    """
    readable = re.sub(r'[^\w.-]+', '_', url.split('://')[-1])
    return f'{readable}-{hashlib.sha256(url.encode()).hexdigest()[:16]}'


def _cloned_from(clone: Path) -> str | None:
    """The URL *clone* was cloned from, as git recorded it; None if it isn't a git clone."""
    try:
        done = subprocess.run(
            ['git', '--git-dir', clone / '.git', 'config', '--local', '--get', 'remote.origin.url'],
            capture_output=True,
            text=True,
        )
    except OSError as exc:
        raise DeepGymError(f'Could not read where {clone} was cloned from: {exc}') from exc
    return done.stdout.strip() if done.returncode == 0 else None


def _clone(url: str, target: Path) -> None:
    """Shallow-clone *url* to *target*, atomically: a failed clone leaves nothing behind.

    Raises:
        DeepGymError: If git is missing, fails, or takes too long.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        clone = Path(tmp) / 'repo'
        try:
            done = subprocess.run(
                ['git', 'clone', '--depth', '1', '--', url, str(clone)],
                capture_output=True,
                text=True,
                timeout=_CLONE_TIMEOUT_S,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise DeepGymError(f'Could not clone {url}: {exc}') from exc
        if done.returncode != 0:
            raise DeepGymError(f'Could not clone {url}: {done.stderr.strip()}')
        try:
            clone.rename(target)
        except OSError as exc:
            # Another process may have cloned it first; its copy is as good as ours.
            if not target.is_dir():
                raise DeepGymError(f'Could not move the clone of {url} into place: {exc}') from exc
