"""Write a DeepGym environment as a Harbor task folder.

The agent runs as the unprivileged ``agent`` user, with no network while it runs. In a
single-turn task it writes ``/app/solution.py`` (``.diff`` or ``.jq`` when the reference
answer is a diff or a jq filter, ``.jq`` for a jq gym without one); in a multi-turn one it
works in ``/app``, which the image fills with the environment's starting files and setup. A
separate, offline verifier sandbox gets only that file or folder (an artifact) and runs the
environment's own DeepGym verifier, with the agent's code isolated from it as in any DeepGym
sandbox: tests/test.sh replays the judge setup and the verifier runs that code as its own
user, which can read neither /tests nor the judge's files. A multi-turn task's verifier
sandbox has an image of its own, where ``/app`` starts empty, so the folder it grades holds
what the agent left and nothing else.

This module is the entry and the single-turn task. The multi-turn task's files are built in
:mod:`deepgym.harbor.export_multi_turn`, and what both share in
:mod:`deepgym.harbor.export_parts`.
"""

from __future__ import annotations

import shlex
import tempfile
from pathlib import Path, PurePosixPath

from deepgym.exceptions import DeepGymError
from deepgym.harbor.export_multi_turn import multi_turn_files
from deepgym.harbor.export_parts import (
    DOCKERFILE,
    INSTALL,
    NEEDS_GIT,
    SOLUTION_PATH,
    WORKDIR,
    install_git,
    task_toml,
    verifier_folder,
)
from deepgym.judge import JudgeJob
from deepgym.models import Environment, MultiTurnEnvironment
from deepgym.registry import verifiers_files
from deepgym.sandboxes.cli import DEFAULT_IMAGE

_HEREDOC_END = 'DEEPGYM_SOLUTION_EOF'

_ANSWER_KINDS = {'.py': 'a Python module', '.diff': 'a unified diff', '.jq': 'a jq filter'}
"""What the agent writes, by the answer file's suffix: that of the environment's reference
answer (:data:`~deepgym.models.REFERENCE_FILES`), which it is graded like."""

_INSTALL_JQ = INSTALL.format('jq') + (
    "\nRUN jq --version | grep -Eq '^jq-(1\\.([7-9]|[1-9][0-9])|[2-9])' "
    "|| { echo 'jq 1.7 or later required' >&2; exit 1; }\n"
)
"""The image steps a jq answer's verifier needs: it runs the agent's filter with jq 1.7 or
later, which the default image lacks. An image whose own jq is older fails to build."""


class TaskExistsError(DeepGymError, FileExistsError):
    """Raise where something is already at the place of the task folder to write."""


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
            task already, if anything has the folder's name (even a broken link, or another
            export's folder that gets there first), or if its reference solution contains
            the heredoc marker. For a multi-turn *env*, also if it has no final verifier, needs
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
    _refuse_existing(task_dir)
    if isinstance(env, MultiTurnEnvironment):
        files = multi_turn_files(env)
    else:
        files = _single_turn_files(env)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Written inside a hidden folder, then moved into place in one step, so an export
    # stopped part way leaves no half-written task for Harbor to run or a rerun to refuse.
    # The task folder is made inside it, not as it: a temporary folder is owner-only. The
    # hidden folder's name is not the task's, so a task name as long as a file name exports.
    with tempfile.TemporaryDirectory(prefix='.deepgym-export-', dir=out_dir) as staging:
        built = Path(staging) / env.name
        for rel, content in files.items():
            path = built / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                path.write_bytes(content)
            else:
                path.write_text(content, encoding='utf-8')
        try:
            built.rename(task_dir)
        except OSError:
            _refuse_existing(task_dir)  # another export, or someone else, got there first
            raise
    return task_dir


def _refuse_existing(task_dir: Path) -> None:
    """Refuse to export over whatever is at *task_dir*: a folder, a file or a link, even a
    broken one.

    Raises:
        TaskExistsError: If anything is there.
    """
    if task_dir.is_symlink() or task_dir.exists():
        raise TaskExistsError(f'{task_dir} already exists; remove it to export again')


def _single_turn_files(env: Environment) -> dict[str, str]:
    """The task files of a single-turn *env*. Its agent writes SOLUTION_PATH, or
    solution.diff or solution.jq beside it when its reference answer is a diff or a jq
    filter, or when it is a jq gym without one.

    Raises:
        DeepGymError: If its reference solution contains the heredoc marker.
    """
    reference = env.reference_solution_path
    suffix = reference.suffix if reference else ('.jq' if env.language == 'jq' else '.py')
    answer = str(PurePosixPath(SOLUTION_PATH).with_suffix(suffix))
    dockerfile = DOCKERFILE.format(image=env.image or DEFAULT_IMAGE, workdir=WORKDIR)
    ask = f'Write your solution as {_ANSWER_KINDS[suffix]} at `{answer}`.'
    files = {
        'instruction.md': f'{env.task.rstrip()}\n\n{ask}\n',
        'task.toml': task_toml(env, answer, env.timeout),
        'environment/Dockerfile': dockerfile
        + (_INSTALL_JQ if suffix == '.jq' else '')
        + _git_step(env, answer),
        **verifier_folder(JudgeJob.for_environment(env, ''), answer),
    }
    if env.reference_solution is not None:
        files['solution/solve.sh'] = _solve_script(env.reference_solution, answer)
    return files


def _git_step(env: Environment, answer: str) -> str:
    """The image step for git (see :func:`install_git`)."""
    own = set(env.support_files)
    if env.verifier_path is not None:
        own = verifiers_files(env.verifier_path.parent)
    sources, repository = {'verifier.py': env.verifier_source}, dict[str, str]()
    for name, text in env.support_files.items():
        (sources if name in own else repository)[name] = text
    # A diff is of the repository too: a line of a readme can stand in it.
    (repository if answer.endswith('.diff') else sources)[answer] = env.reference_solution or ''
    return install_git(sources, repository)


def git_note(task: Path) -> str:
    """What to tell whoever exported *task*, if its image has to have git; else nothing."""
    dockerfile = (task / 'environment' / 'Dockerfile').read_text(encoding='utf-8')
    if NEEDS_GIT not in dockerfile:
        return ''
    image = dockerfile.partition('\n')[0].removeprefix('FROM ')
    return f'{task.name} calls git, so its image, {image}, has to have git, or apt to install it'


def _solve_script(reference: str, answer: str) -> str:
    """solution/solve.sh: write the reference solution to the agent's *answer* path as it is, with
    a newline at its end.

    Raises:
        DeepGymError: If *reference* has a line equal to the heredoc's end marker.
    """
    if _HEREDOC_END in reference.splitlines():
        raise DeepGymError(f'The reference solution contains the line {_HEREDOC_END}')
    # Blank lines at the end of a diff can be lines of its last hunk: git refuses it without them.
    body = reference.removesuffix('\n')
    target = shlex.quote(answer)
    return f"#!/bin/bash\ncat > {target} <<'{_HEREDOC_END}'\n{body}\n{_HEREDOC_END}\n"
