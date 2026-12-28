"""Export a set of environments into one folder of Harbor tasks, listed in manifest.json.

The environments can be registered names, folders, the members of a registered set
(:func:`~deepgym.registry.set_entries`) and those of a DeepGym UI task set
(:func:`~deepgym.console.taskset_store.taskset_environments`). The manifest lists each task
folder with the environment it came from, the deepgym version that exported it, the
environment's fingerprint (the ``environment_sha256`` DeepGym traces record) and the QA
checks its approval record holds.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from deepgym import __version__
from deepgym.exceptions import DeepGymError
from deepgym.factory.approval import read_approval
from deepgym.file_writing import write_atomically
from deepgym.harbor.export import export_environment
from deepgym.qa.report import QAStatus
from deepgym.registry import (
    entry_label,
    environment_dir,
    load_environment,
    load_environment_dir,
    registered_entry,
)
from deepgym.traces.schema import environment_sha256

MANIFEST_FILE = 'manifest.json'


class TaskQA(BaseModel):
    """The QA evidence of an exported task's environment."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    approval: Literal['pass', 'fail', 'none']
    """'pass': its approval.json holds a passing QA report and matches the folder as it was
    exported; 'fail': it has one that doesn't; 'none': it has none."""

    checks: dict[str, QAStatus] = Field(default_factory=dict)
    """Each check of the approved QA report and its status, 'skip' for one that did not run;
    empty unless approval passed."""


class ExportedTask(BaseModel):
    """One task folder of an export, and where it came from."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    folder: str
    """The task folder, beside manifest.json."""

    environment: str
    """The DeepGym environment it was exported from: its registry label or folder name."""

    deepgym_version: str
    """The deepgym version that exported it."""

    environment_sha256: str
    """The environment's fingerprint, as a DeepGym trace of it records it."""

    qa: TaskQA


class ExportManifest(BaseModel):
    """manifest.json: every task deepgym exported into the folder, by folder name."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    tasks: list[ExportedTask]


def export_set(
    targets: Sequence[str | Path], out_dir: Path
) -> tuple[list[ExportedTask], dict[str, Exception]]:
    """Export each of *targets* once into *out_dir*, listing each new task in its
    manifest.json, beside those it already lists, as soon as it is written. A registered
    name stands for its registry label, so two names of one environment export it once. A
    target that does not export is left out.

    Args:
        targets: Registered environment names, and environment folders as Paths.
        out_dir: Parent folder of the task folders; created if missing.

    Returns:
        The tasks exported, and why each target that did not export failed, by target: an
        OSError if its task could not be written.

    Raises:
        ValueError: If *out_dir* has a manifest.json that is not one this function writes;
            nothing is exported then.
    """
    manifest = out_dir / MANIFEST_FILE
    tasks = {task.folder: task for task in _listed(manifest)}
    exported: list[ExportedTask] = []
    failed: dict[str, Exception] = {}
    seen: set[str | Path] = set()
    for target in targets:
        try:
            name = _label(target)
            if name in seen:
                continue
            seen.add(name)
            task = _export(name, out_dir)
        except (DeepGymError, ValueError, OSError) as exc:
            failed[str(target)] = exc
            continue
        exported.append(task)
        tasks[task.folder] = task
        listed = ExportManifest(tasks=sorted(tasks.values(), key=lambda each: each.folder))
        write_atomically(manifest, listed.model_dump_json(indent=2) + '\n')
    return exported, failed


def _label(target: str | Path) -> str | Path:
    """The registry label of registered name *target*; a folder, or a name no registry entry
    has, as it is."""
    if isinstance(target, Path):
        return target
    entry = registered_entry(target)
    return target if entry is None else entry_label(entry)


def _listed(manifest: Path) -> list[ExportedTask]:
    """The tasks *manifest* lists; none if there is no such file.

    Raises:
        ValueError: If it is not a manifest :func:`export_set` writes.
    """
    if not manifest.is_file():
        return []
    try:
        return ExportManifest.model_validate_json(manifest.read_text(encoding='utf-8')).tasks
    except ValueError as exc:
        raise ValueError(f'{manifest} was not written by deepgym harbor export') from exc


def _export(target: str | Path, out_dir: Path) -> ExportedTask:
    """Export *target* into *out_dir* and describe the task folder it became."""
    try:
        if isinstance(target, Path):
            name, env, env_dir = target.name, load_environment_dir(target), target
        else:
            name, env, env_dir = target, load_environment(target), environment_dir(target)
        fingerprint, qa = environment_sha256(env), _qa(env_dir)
    except OSError as exc:  # A file of its own. One that comes later is of the place to write to.
        raise ValueError(str(exc)) from exc
    return ExportedTask(
        folder=export_environment(env, out_dir).name,
        environment=name,
        deepgym_version=__version__,
        environment_sha256=fingerprint,
        qa=qa,
    )


def _qa(env_dir: Path | None) -> TaskQA:
    """The QA evidence of the environment in *env_dir* (None for one built in code)."""
    if env_dir is None:
        return TaskQA(approval='none')
    check, approval = read_approval(env_dir)
    if check.status != 'pass' or approval is None:
        return TaskQA(approval='none' if check.status == 'skip' else 'fail')
    report = approval.report
    ran = {each.name: each.status for each in report.checks}
    return TaskQA(approval='pass', checks=ran | dict.fromkeys(report.not_run, 'skip'))
