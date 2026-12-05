"""Write a DeepGym environment as a Harbor task folder.

The agent runs as the unprivileged ``agent`` user, with no network while it runs. In a
single-turn task it writes ``/app/solution.py``; in a multi-turn one it works in ``/app``,
which the image fills with the environment's starting files and setup. A separate, offline
verifier sandbox gets only that file or folder (an artifact) and runs the environment's own
DeepGym verifier, with the agent's code isolated from it as in any DeepGym sandbox:
tests/test.sh replays the judge setup and the verifier runs that code as its own user,
which can read neither /tests nor the judge's files. A multi-turn task's verifier sandbox
has an image of its own, where ``/app`` starts empty, so the folder it grades holds what
the agent left and nothing else.

This module is the entry and the single-turn task. The multi-turn task's files are built in
:mod:`deepgym.harbor.export_multi_turn`, and what both share in
:mod:`deepgym.harbor.export_parts`.
"""

from __future__ import annotations

import shlex
from pathlib import Path, PurePosixPath

from deepgym.exceptions import DeepGymError
from deepgym.harbor.export_multi_turn import multi_turn_files
from deepgym.harbor.export_parts import (
    DOCKERFILE,
    SOLUTION_PATH,
    WORKDIR,
    task_toml,
    verifier_folder,
)
from deepgym.judge import JudgeJob
from deepgym.models import Environment, MultiTurnEnvironment
from deepgym.sandboxes.cli import DEFAULT_IMAGE

_HEREDOC_END = 'DEEPGYM_SOLUTION_EOF'


def export_environment(env: Environment | MultiTurnEnvironment, out_dir: Path) -> Path:
    """Write *env* as a Harbor task folder named after it inside *out_dir*.

    A multi-turn environment becomes a task whose agent works in ``/app``. The image holds
    the environment's files and has run its setup, the final verifier grades the folder as
    the agent left it, and the reference actions become solution/solve.sh. Only that folder
    reaches the verifier, whose own image (tests/Dockerfile) is the environment's base
    image with an empty ``/app``: nothing the agent changes elsewhere is graded, and nothing
    the setup made elsewhere is there. Root takes the folder over first: links that lead
    out of it are removed, and owners, setuid, setgid and sticky bits, and write access for
    group and others, are not kept. Setup runs once, when the agent's image is built: the
    files it makes are kept, the processes it starts are not, and its output is not shown
    to the agent. The agent's own time and step limits are the Harbor run's, not the
    environment's ``max_steps`` and ``timeout_per_step``.

    The task's tests/test.sh writes reward 0, with the reason, for what the agent's work
    did to the grade: a folder root can't take over (an entry it can't look at, or too many
    to check in time), and a verifier that was killed at its time limit or printed no
    verdict after it read that work. A failure before then is the task's own: no reward.

    Args:
        env: A single-turn environment with its own verifier, or a multi-turn one with a
            final verifier.
        out_dir: Parent folder; created if missing.

    Returns:
        The new task folder.

    Raises:
        DeepGymError: If *env* is unnamed, benchmark-backed, snapshot-backed or a Harbor
            task already, if the folder exists, or if its reference solution contains the
            heredoc marker. For a multi-turn *env*, also if it has no final verifier, needs
            what a Harbor task can't carry (a desktop, API tools, a root service started at
            boot, a step verifier, volumes, a verifier that reads the agent's home or its
            final reply), has a starting file outside the work directory, or a reference
            action a script can't replay.
    """
    if hasattr(env, 'run_with_deepgym') or hasattr(env, 'prepare_batch_requests'):
        raise DeepGymError(f'{env.name} scores itself, so it has no verifier to export')
    if not env.name or PurePosixPath(env.name).name != env.name or env.name in ('.', '..'):
        raise DeepGymError(f'Cannot name a task folder {env.name!r}')
    if env.snapshot:
        raise DeepGymError(
            f'{env.name} boots from the snapshot {env.snapshot!r}, which a Harbor task '
            "can't carry; to export it, drop the snapshot and set an image that has its "
            'dependencies'
        )
    task_dir = out_dir / env.name
    if task_dir.exists():
        raise DeepGymError(f'{task_dir} already exists; remove it to export again')
    if isinstance(env, MultiTurnEnvironment):
        files = multi_turn_files(env)
    else:
        files = _single_turn_files(env)
    for rel, content in files.items():
        path = task_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding='utf-8')
    return task_dir


def _single_turn_files(env: Environment) -> dict[str, str]:
    """The task files of a single-turn *env*, whose agent writes SOLUTION_PATH.

    Raises:
        DeepGymError: If its reference solution contains the heredoc marker.
    """
    files = {
        'instruction.md': (
            f'{env.task.rstrip()}\n\nWrite your solution as a Python module at `{SOLUTION_PATH}`.\n'
        ),
        'task.toml': task_toml(env, SOLUTION_PATH, env.timeout),
        'environment/Dockerfile': DOCKERFILE.format(
            image=env.image or DEFAULT_IMAGE, workdir=WORKDIR
        ),
        **verifier_folder(JudgeJob.for_environment(env, '')),
    }
    if env.reference_solution is not None:
        files['solution/solve.sh'] = _solve_script(env.reference_solution)
    return files


def _solve_script(reference: str) -> str:
    """solution/solve.sh: write the reference solution to the solution path.

    Raises:
        DeepGymError: If *reference* has a line equal to the heredoc's end marker.
    """
    if _HEREDOC_END in reference.splitlines():
        raise DeepGymError(f'The reference solution contains the line {_HEREDOC_END}')
    body = reference.rstrip('\n')
    target = shlex.quote(SOLUTION_PATH)
    return f"#!/bin/bash\ncat > {target} <<'{_HEREDOC_END}'\n{body}\n{_HEREDOC_END}\n"
