"""How to go on with a build that ended without a gym: in its own workspace if it can, else anew."""

from __future__ import annotations

import os
import shlex
from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import JsonValue

from deepgym.factory.build_record import BuildRecord
from deepgym.factory.build_store import (
    BUILDS_DIR_ENV,
    agent_home,
    builds_dir,
    load_builds,
    read_events,
    usual_builds_dir,
)
from deepgym.factory.builder_git import head, repository


def session_id(events: Sequence[Mapping[str, JsonValue]]) -> str:
    """The id of the Claude Code session that printed *events*, once one of its steps has a result:
    stopped before that, it may have kept nothing to go on with (seen with 2.1.358). '' until then.
    """
    results = (event for event in reversed(events) if event.get('type') == 'user')
    return str(next(results, {}).get('session_id', ''))


def last_build_in(directory: Path, workspace: str) -> BuildRecord | None:
    """The newest build in *directory* that worked in *workspace*: the one ``--resume`` takes."""
    return next((build for build in load_builds(directory) if build.workspace == workspace), None)


def why_not(record: BuildRecord, directory: Path | None = None) -> str:
    """Why the agent of the build *record* cannot go on where it stopped, '' if it can. *directory*
    holds the records if :func:`builds_dir` does not."""
    if record.gym_path:
        return 'it has left a gym'
    if record.repair or not record.headless or record.agent != 'claude':
        return 'only a --headless build of a new gym with --agent claude does'
    if record.source_redacted:
        return 'its record does not hold the whole address of its source'
    directory = directory or builds_dir()
    if session_id(read_events(directory, record.id)) and agent_home(directory, record.id).is_dir():
        return ''
    return 'its agent had not begun, or its session is gone'


def moved_from(record: BuildRecord) -> str | None:
    """The commit that the source of the build *record* was at as the build began, if it is at
    another one now. None if it is not, or if nobody can tell."""
    was = record.source_commit
    return was if was and head(repository(record.source)) != was else None


def again(record: BuildRecord, directory: Path | None = None) -> str:
    """The command that lets the build *record* go on or, where that cannot be, starts it again.
    *directory* is that of :func:`why_not`."""
    if not why_not(record, directory):
        agreed = ['--unsafe-local-qa'] if record.unsafe_local_qa else []
        arguments = ['build', '--resume', record.workspace, *agreed]
    elif record.source_redacted:  # The record does not hold the source as it was typed.
        return 'run the same command again'
    else:  # The person's own file, which they may have corrected since, and not its old words.
        anew = record.model_copy(update={'request': record.request_file or record.request})
        arguments = anew.arguments(headless=record.headless)
    command, place = shlex.join(['deepgym', *arguments]), directory or builds_dir()
    # The variable may be set for this one command alone.
    if os.environ.get(BUILDS_DIR_ENV) or place != usual_builds_dir():
        return f'{BUILDS_DIR_ENV}={shlex.quote(str(place))} {command}'
    return command
