"""Keep what the agent of a build reads apart from the folders of other builds."""

from __future__ import annotations

import sys
from collections.abc import Iterable
from contextlib import suppress
from pathlib import Path

from deepgym.factory.build_store import (
    BUILDS_DIR_ENV,
    builds_dir,
    load_build,
    usual_builds_dir,
)
from deepgym.factory.builder_source import AgentRefusedError
from deepgym.factory.builder_system import system_paths
from deepgym.folder_links import as_stored, within


def check_no_build(source: Path) -> None:
    """Refuse to build from a folder of all builds, or from the folder of one of them.

    Raises:
        AgentRefusedError: With what to do.
    """
    folder = as_stored(source)
    build = folder.parent if folder.name == 'home' else folder
    if folder in _all_builds() or load_build(build.parent, build.name):
        raise AgentRefusedError(
            f'The folder you build from belongs to other builds: {source}. Copy what you need '
            'into a folder of its own, and build from that one.'
        )


def every_agent_reads() -> tuple[str, ...]:
    """The folders that the agent of a build reads whatever its source is: those of this Python and
    of the system."""
    return (sys.prefix, sys.base_prefix, *system_paths())


def check_apart(folder: str, *, is_source: bool = False) -> None:
    """Refuse a build on Linux whose agent reads a *folder* that holds the folder of all builds:
    there the two must be apart.

    Raises:
        AgentRefusedError: With how to start the build.
    """
    builds = builds_dir()
    if sys.platform != 'linux' or not within(builds, [Path(folder).resolve()]):
        return
    where, way = f'{folder}, which the agent reads', 'Give'
    if is_source and not within(builds, [Path(each).resolve() for each in every_agent_reads()]):
        where, way = 'the folder you build from', 'Build from the folder of your project, or give'
    raise AgentRefusedError(
        f'DeepGym keeps its builds in {builds}, inside {where}. On Linux the two must be apart.\n'
        f'{way} the builds another folder: {BUILDS_DIR_ENV}=/some/other/folder deepgym build ...'
    )


def other_builds(home: Path, readable: Iterable[Path]) -> list[Path]:
    """The folders of builds that are closed to an agent which has its *home* in none of them: the
    one that is chosen and the usual one, where one of the *readable* paths holds it, or a folder of
    the system, which every agent reads. Each is made if it is not there, and so closed from the
    start."""
    own, opened = as_stored(home), [*map(as_stored, readable), *map(Path, system_paths())]
    folders = [
        folder
        for folder in _all_builds()
        if not own.is_relative_to(folder) and within(folder, opened)
    ]
    for folder in folders:
        with suppress(OSError):  # Where this user may not write, no other build keeps its files.
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    return folders


def _all_builds() -> list[Path]:
    """The folder of all builds that is chosen, and the usual one if that is another."""
    return list(dict.fromkeys(map(as_stored, (builds_dir(), usual_builds_dir()))))
