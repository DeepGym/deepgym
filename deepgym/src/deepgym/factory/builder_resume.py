"""Go on with a headless build that ended without a gym, in its own workspace."""

from __future__ import annotations

import sys
from pathlib import Path

from deepgym.factory.build_again import moved_from, why_not
from deepgym.factory.build_ending import ending
from deepgym.factory.build_record import BuildRecord
from deepgym.factory.build_store import agent_home, builds_dir, load_builds
from deepgym.factory.builder import author_gym, gym_image
from deepgym.factory.builder_preview import validate_preview_mode
from deepgym.factory.builder_process import left_cli
from deepgym.factory.builder_source import check_source
from deepgym.factory.builder_start import (
    TO_WATCH,
    UNSAFE_LOCAL_QA,
    NotReadyError,
    check_ready,
    check_system,
)
from deepgym.factory.builder_steps import reopened
from deepgym.factory.builder_workspace import local_path
from deepgym.factory.host_cli import host_cli
from deepgym.factory.node_check import check_node


def resume(workspace: Path, *, unsafe_local_qa: bool, image: str | None) -> BuildRecord:
    """Let the agent of the build in *workspace* go on where it stopped. Then check the gym that it
    leaves, as :func:`~deepgym.factory.builder.build` does, which says what else this raises. What
    was asked of the build stays as it was. Only *image*, if given, takes the place of its image.

    Raises:
        NotReadyError: If no build can go on there, or not yet, or something that it needs is
            missing. Nothing was started.
    """
    check_system()
    record = _ended(str(workspace.expanduser().resolve()))
    agent, mode, source = record.agent, record.mode, record.source
    image = gym_image(record.image if image is None else image, mode)
    validate_preview_mode(mode, unsafe_local_qa)
    if (local := local_path(source)) and not local.exists():
        raise NotReadyError(f'The source of this build is gone: {source}')
    check_source(agent, source)
    print(_as_asked(record, image), flush=True)
    cli = host_cli(agent, source)
    limits = check_ready(agent, mode, image)
    check_node(agent, cli[0])
    if mode == 'local':
        print(UNSAFE_LOCAL_QA, file=sys.stderr, flush=True)
    print(f'Claude Code goes on now, on its own. {TO_WATCH}', flush=True)
    with reopened(record.model_copy(update={'image': image}), cli) as build:
        author_gym(build, limits)
    return build.log.record


def _as_asked(record: BuildRecord, image: str | None) -> str:
    """What the build *record* goes on with, before anything starts. Its *image* and its source may
    not be what they were."""
    place = f'--mode {record.mode}'
    if image:
        place += f' and --image {image}'
        if image != record.image:
            place += f' in place of {record.image or "the default image"}'
    said = f'Going on with the build from {record.source}. Its gym is checked with {place}.'
    if was := moved_from(record):
        said += (
            f'\nThe source has changed since: it was at commit {was[:12]} when this build began. '
            'The agent is told to stay with that commit.'
        )
    return said


def _ended(workspace: str) -> BuildRecord:
    """The build in the folder *workspace*, which has ended and can go on. Raise a NotReadyError if
    there is none."""
    if not Path(workspace).is_dir():
        raise NotReadyError(f'There is no folder {workspace}')
    builds = load_builds(directory := builds_dir())
    record = next((build for build in builds if build.workspace == workspace), None)
    if record is None:
        raise NotReadyError(
            f'No build has worked in {workspace}, as far as {directory} says. --resume takes the '
            'folder that a build names as its workspace'
        )
    if record.status == 'running':
        raise NotReadyError(f'The build in {workspace} still runs')
    if why := why_not(record):
        raise NotReadyError(f'The build in {workspace} cannot go on: {why}.\n{ending(record)}')
    if (envs := Path(workspace, 'envs')).is_symlink() or envs.exists() and not envs.is_dir():
        raise NotReadyError(
            f'{envs} is no folder of its own. Put the folder with the gym back there, or move '
            'away what is there to begin with an empty one'
        )
    if left := left_cli(agent_home(directory, record.id)):
        raise NotReadyError(
            f'Claude Code still works in {workspace}: it went on by itself when the build was '
            f'killed. Wait until its process {left} has ended, or end it with kill {left}'
        )
    return record
