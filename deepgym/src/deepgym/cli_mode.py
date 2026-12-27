"""Where a command runs verifiers and solutions: its ``--mode``, and what ``deepgym run`` says
before a grader that an agent wrote runs on this machine."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from deepgym.core import DeepGym
from deepgym.models import Environment, MultiTurnEnvironment
from deepgym.sandboxes import PROVIDERS

_WRITTEN_BY_AN_AGENT = (
    "WARNING: an agent wrote this gym's grader (verifier.py), and it runs on this machine as your "
    'user. It can read and change your files, your logins included. If you have not read it, use '
    '--mode docker, which runs it in a container.'
)


def add_mode(parser: argparse.ArgumentParser, default: str = 'local') -> None:
    parser.add_argument(
        '--mode',
        default=default,
        choices=['local', 'daytona', 'auto', *PROVIDERS],
        help='Where verifiers and solutions run: local is this machine, and auto is daytona if '
        'DAYTONA_API_KEY is set, else local (default: %(default)s)',
    )


def warn_of_an_agents_grader(
    dg: DeepGym, env: Environment | MultiTurnEnvironment, folder: Path | None
) -> None:
    """Say on stderr that the grader of *env* runs on this machine, if *dg* runs it here and an
    agent wrote it. The gym is in *folder*, unless it is built in code. A multi-turn gym scores no
    single answer, so its grader does not run."""
    here = dg.backend == 'local' and not isinstance(env, MultiTurnEnvironment)
    if here and folder and _from_a_build(env, folder):
        print(_WRITTEN_BY_AN_AGENT, file=sys.stderr)


def _from_a_build(env: Environment, folder: Path) -> bool:
    """Whether *env*, in *folder*, has the grader of a gym that is still where a build of this user
    left it, or is the gym that a build delivered, unchanged, under any name and wherever it lies
    now. A Harbor task has no such grader."""
    from deepgym.factory.build_store import builds_dir, load_builds
    from deepgym.traces.schema import environment_sha256

    if not (grader := _grader(folder)):
        return False
    for build in load_builds(builds_dir()):
        if build.environment_sha256 == environment_sha256(
            env.model_copy(update={'name': build.gym})
        ):
            return True
        gyms = [Path(build.workspace, 'envs', build.gym)] if build.gym else []
        gyms += [Path(build.gym_path)] if build.gym_path else []
        if grader in map(_grader, gyms):
            return True
    return False


def _grader(gym: Path) -> bytes:
    """The code of the grader in *gym*, or nothing where none can be read."""
    try:
        return (gym / 'verifier.py').read_bytes()
    except OSError:
        return b''
