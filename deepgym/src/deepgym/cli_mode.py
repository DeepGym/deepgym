"""Where a command runs verifiers and solutions: its ``--mode``, and what it says before they run on
this machine."""

from __future__ import annotations

import argparse
import ast
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from deepgym.core import DeepGym
from deepgym.judge import local_isolation_kind
from deepgym.sandboxes import MODES
from deepgym.verifier_template import parse_python

if TYPE_CHECKING:
    from deepgym.factory.build_record import BuildRecord


def add_mode(parser: argparse.ArgumentParser, default: str = 'local') -> None:
    parser.add_argument(
        '--mode',
        default=default,
        choices=MODES,
        help='Where verifiers and solutions run: local is this machine, and auto is daytona if '
        'DAYTONA_API_KEY is set, else local (default: %(default)s)',
    )


def warn_before_local_runs(dg: DeepGym, gyms: Sequence[str | Path]) -> None:
    """Say on stderr, each in one line for all of *gyms*, that *dg* runs graders on this machine
    that an agent wrote, and that answers get no verdict here since they start programs, for which
    macOS has no sandbox. A gym is a folder or a registered name."""
    if dg.backend != 'local':
        return
    if written := _from_builds(gyms):
        print(
            f'WARNING: an agent wrote {_of("grader (verifier.py)", written, gyms)}, and it runs on '
            'this machine as your user. It can read and change your files, your logins included. '
            'If you have not read it, use --mode docker, which runs it in a container.',
            file=sys.stderr,
        )
    starting = [gym for gym in gyms if (folder := folder_of(gym)) and _starts_programs(folder)]
    if starting and local_isolation_kind() == 'macos':
        print(
            f'WARNING: {_of("answers", starting, gyms)} start other programs '
            '(allow_subprocess=True in verifier.py). With --mode local on a Mac they get no '
            'verdict, because macOS cannot keep such programs in a sandbox. Use --mode docker, e2b '
            'or modal, or a Linux machine.',
            file=sys.stderr,
        )


def _of(part: str, found: Sequence[str | Path], gyms: Sequence[str | Path]) -> str:
    """Whose *part* it is, in words: that of the gym, or of the ones *found* among several."""
    if len(gyms) == 1:
        return f"this gym's {part}"
    return f'the {part} of {len(found)} of these {len(gyms)} gyms ({", ".join(map(str, found))})'


def _starts_programs(gym: Path) -> bool:
    """Whether the grader in *gym* lets an answer start other programs."""
    try:
        tree = parse_python(_grader(gym).decode())
    except (SyntaxError, ValueError):  # which is for the command to say
        return False
    given = (node for node in ast.walk(tree) if isinstance(node, ast.keyword))
    return any(k.arg == 'allow_subprocess' and ast.unparse(k.value) == 'True' for k in given)


def _from_builds(gyms: Sequence[str | Path]) -> list[str | Path]:
    """Those of *gyms* with the grader of a gym that is still where a build of this user left it,
    or that a build delivered as they are, under any name and wherever they lie now. A Harbor
    task has no such grader."""
    from deepgym.factory.build_store import builds_dir, load_builds

    if not (builds := load_builds(builds_dir())):
        return []
    graders = {grader for build in builds for grader in _left_by(build)}
    delivered = [(b.gym, b.environment_sha256) for b in builds if b.gym and b.environment_sha256]
    return [
        gym
        for gym in gyms
        if (folder := folder_of(gym))
        and (grader := _grader(folder))
        and (grader in graders or _is_one_of(folder, delivered))
    ]


def build_of(gym: Path) -> BuildRecord | None:
    """The last build of this user that left the grader of the gym in the folder *gym*: there, or
    where the gym was copied or moved from."""
    from deepgym.factory.build_store import builds_dir, load_builds

    grader = _grader(gym)
    builds = load_builds(builds_dir()) if grader else []  # The newest first.
    return next((build for build in builds if grader in _left_by(build)), None)


def where_for_qa(gym: Path) -> list[str]:
    """The arguments of ``deepgym qa`` that say where it can run for the gym in the folder *gym*:
    there where its build ran, or else the model whose commands are among its controls."""
    from deepgym.qa.run_answers import commands_of_a_model

    if (gym / 'task.toml').is_file():
        return ['--mode', 'e2b']  # Local mode grades no Harbor task, and Docker only a few.
    if (built := build_of(gym)) and built.where_for_qa:
        return built.where_for_qa
    _, mode = commands_of_a_model(gym) or (None, '')
    return ['--mode', mode, *['--allow-local-exec'] * (mode == 'local')] if mode else []


def _left_by(build: BuildRecord) -> list[bytes]:
    """The graders in the two folders where *build* left its gym: the workspace, and beside it."""
    left = [Path(build.workspace, 'envs', build.gym)] if build.gym else []
    left += [Path(build.gym_path)] if build.gym_path else []
    return [_grader(gym) for gym in left]


def folder_of(gym: str | Path) -> Path | None:
    """The folder of *gym*, or None: it is built in code, or its name does not load, which is for
    the command to say."""
    from deepgym.registry import environment_dir

    try:
        return gym if isinstance(gym, Path) else environment_dir(gym)
    except ValueError:
        return None


def _is_one_of(folder: Path, delivered: Sequence[tuple[str, str]]) -> bool:
    """Whether the gym in *folder* is one of those *delivered*, each a name and a hash."""
    from deepgym.registry import load_environment_dir
    from deepgym.traces.schema import environment_sha256

    try:
        env = load_environment_dir(folder)
        return any(
            environment_sha256(env.model_copy(update={'name': name})) == digest
            for name, digest in delivered
        )
    except (OSError, ValueError):  # which is for the command to say
        return False


def _grader(gym: Path) -> bytes:
    """The code of the grader in *gym*, or nothing where none can be read."""
    try:
        return (gym / 'verifier.py').read_bytes()
    except OSError:
        return b''
