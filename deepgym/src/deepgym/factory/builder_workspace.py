"""The folder a build works in: made empty outside the source, and left with one gym."""

from __future__ import annotations

import contextlib
import os
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from deepgym.factory.builder_gate import open_directory, open_regular_file
from deepgym.qa.evidence import shown
from deepgym.redaction import Scrub
from deepgym.registry import UnknownEnvironmentError, refuse_no_gym

SET_ASIDE = 'SET_ASIDE.md'
"""The file by which the agent gives up a gym under ``envs/``, with the reason in its first line.
It needs no command to delete or move the folder: not every headless agent may run one."""
_NO_WORKSPACE = 'Cannot create --out {}. Choose a new, writable directory.'


class SeveralGymsError(ValueError):
    """The agent left more than one gym and did not say which one to check."""


def check_out(source: str, out: Path) -> Path:
    """Return the whole path of *out*, where a build from *source* can make its workspace.

    Raises:
        ValueError: If it is in the source, or something is there already.
    """
    workspace = out.expanduser().absolute()
    if (local := local_path(source)) and workspace.resolve().is_relative_to(local):
        raise ValueError(f'--out must be outside {local}. Choose a new sibling directory.')
    if os.path.lexists(workspace):
        raise ValueError(_NO_WORKSPACE.format(workspace))
    return workspace


def local_path(source: str) -> Path | None:
    """The path of a *source* on this machine, or None for a URL."""
    return None if urlsplit(source).scheme in {'http', 'https'} else Path(source)


def new_workspace(source: str, out: Path | None) -> Path:
    """Create an empty workspace outside the source, including when the source is cwd."""
    parent = Path.cwd()
    if out is None:
        if (local := local_path(source)) and parent.is_relative_to(local):
            parent = local.parent
            if parent == local:
                raise ValueError('Choose a source below the filesystem root or on another volume.')
        return Path(tempfile.mkdtemp(prefix='deepgym-build-', dir=parent))
    workspace = check_out(source, out)
    try:
        workspace.mkdir(parents=True, mode=0o700)
    except OSError as exc:
        raise ValueError(_NO_WORKSPACE.format(workspace)) from exc
    return workspace.resolve()


def only_gym(envs: Path, scrub: Scrub) -> tuple[Path, dict[str, str]]:
    """Return the one gym folder the agent left under *envs*, and why it set aside each other
    one, by name. The reasons are redacted by *scrub*, also in an error.

    Raises:
        SeveralGymsError: If more than one is not set aside.
        ValueError: If each one is, or none is there, or the one is a symlink.
    """
    if envs.is_symlink() or not envs.is_dir():
        raise ValueError(f'Expected a directory at {envs}. QA did not run.')
    folders = sorted(path for path in envs.iterdir() if path.is_dir())
    aside = {path.name: why for path in folders if (why := _set_aside(path, scrub)) is not None}
    gyms = [path for path in folders if path.name not in aside and _is_gym(path)]
    if len(gyms) > 1:
        names = ', '.join(path.name for path in gyms)
        raise SeveralGymsError(
            f'The agent left {len(gyms)} gyms under {envs}: {names}. A build checks one, so QA '
            'did not run.'
        )
    if not gyms and aside:
        why = '; '.join(f'{name}: {reason.rstrip(".")}' for name, reason in aside.items())
        raise ValueError(f'The session ended and left no gym to check. The agent gave up {why}.')
    if not gyms:
        deeper = sorted(task.parent for task in envs.glob('*/*/task.md'))
        there = f' There is one in {shown(str(deeper[0]), scrub)}.' if deeper else ''
        raise ValueError(f'The session ended and left no gym in {envs}.{there}')
    gym = gyms[0]
    if gym.is_symlink():
        raise ValueError(f'The gym at {gym} is a symlink. QA needs a self-contained folder.')
    return gym, aside


def _is_gym(folder: Path) -> bool:
    """Whether *folder* has anything of a gym in it. What a program leaves for itself has not, such
    as __pycache__, or the .claude of Claude Code in each folder where its shell has stood (seen
    with 2.1.352 and 2.1.358). A link counts, which nothing here follows, and so does a folder that
    cannot be read: what is wrong with them is said later."""
    try:
        with contextlib.suppress(OSError):
            if not folder.is_symlink():
                refuse_no_gym(folder)
    except UnknownEnvironmentError:
        return False
    return True


def _set_aside(gym: Path, scrub: Scrub) -> str | None:
    """Why the agent set *gym* aside, or None if it did not. A link is no such file."""
    try:
        with open_directory(gym) as folder, open_regular_file(SET_ASIDE, folder) as file:
            line = file.readline().decode('utf-8', errors='replace')
    except (OSError, ValueError):
        return None
    return shown(line.strip(), scrub) or 'no reason given'
