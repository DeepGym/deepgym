"""What a person can do now: what ``deepgym qa ENV`` says last, and where no answer is taken."""

from __future__ import annotations

import argparse
import shlex
import shutil
from contextlib import suppress
from pathlib import Path

import deepgym
from deepgym.cli_answers import loaded
from deepgym.cli_mode import build_of, folder_of
from deepgym.exceptions import IncompatibleTaskError
from deepgym.factory.approval import folder_argument, gym_argument
from deepgym.factory.build_ending import SECOND_AI, as_controls
from deepgym.harbor.environment import HarborEnvironment
from deepgym.models import Environment, MultiTurnEnvironment
from deepgym.qa.answer_files import answer_suffix, meant_right
from deepgym.qa.answers import to_settle
from deepgym.qa.episode_mutants import coding_episode
from deepgym.qa.report import ANSWERS_CHECK, QAReport

_ONCE_SETTLED = (
    'As wrong it becomes a control in controls/must_fail/, and QA fails if it gets full marks. '
    'As right it becomes one in controls/must_pass/, and QA fails if it gets less. As open, QA '
    'names it and does not grade it.'
)
_SHORTCUT = (
    'QA stays INCONCLUSIVE until an answer in controls/must_zero/ shows that a shortcut earns '
    'nothing.'
)
_SHORTCUT_OF_HARBOR = (
    'QA stays INCONCLUSIVE until a script in controls/must_zero/ shows that a shortcut earns '
    'nothing, and your tests can tell its 0 from that of the untouched task. How to do that: '
    'https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/environments/'
    'importers.md#have-a-harbor-task-pass-qa'
)
_SECOND_AI_FOR_HARBOR = (
    'in ten minutes to two hours. Its model provider gets the instruction, the solution and what '
    "it reads on the agents' machine"
)
"""As :data:`~deepgym.factory.build_ending.SECOND_AI`, for a Harbor task."""


def next_steps(report: QAReport, target: str | Path, args: argparse.Namespace) -> list[str]:
    """What is left to do after *report*, which ``deepgym qa`` with *args* made of *target*, in the
    order to do it: settle the answers that it leaves to a person, add the shortcut that it asks
    for, or get new answers, unless a second AI has just written some."""
    checks = {check.name: check for check in report.checks}
    asked = to_settle(checks[ANSWERS_CHECK]) if ANSWERS_CHECK in checks else []
    name = gym_argument(target)
    steps = []
    if asked:
        meant = 'right' if meant_right(asked[0]) else 'wrong'
        command = f'deepgym settle {name} {shlex.quote(asked[0])} --as {meant} --by NAME --why TEXT'
        steps.append('If the verifier is mistaken, repair it and run QA again.')
        if any(map(meant_right, asked)):
            steps.append(
                'If the task can be read in two ways, make it clear there, as long as nobody has '
                'trained on the gym, and then settle the answer.'
            )
        steps += [
            f'To settle one for good, as wrong, right or open: {command}',
            _ONCE_SETTLED,
        ]
    asks = report.status == 'inconclusive' and any(c.no_shortcut_control for c in report.checks)
    # Somebody may have begun to change the gym while QA ran, so that it does not load any more.
    with suppress(OSError, ValueError):
        # Until the reference gets through, something else is missing.
        if asks and 'reference_passes' in checks and checks['reference_passes'].passed:
            harbor = isinstance(loaded(target), HarborEnvironment)
            steps.append(_SHORTCUT_OF_HARBOR if harbor else _SHORTCUT)
        if report.passed and ANSWERS_CHECK in checks and not args.second_ai:
            steps.append('This pass means that the answers known so far score as they should.')
            steps += _for_new_ones(loaded(target), name, args)
    return steps


def _for_new_ones(
    env: Environment | MultiTurnEnvironment, name: str, args: argparse.Namespace
) -> list[str]:
    """How to get new answers to *env*, by its *name* on the command line, where QA ran."""
    harbor, suffix = isinstance(env, HarborEnvironment), answer_suffix(env)
    mode = 'e2b' if harbor else args.mode  # The scripts for a Harbor task run there alone.
    command = f'deepgym qa {name}' + ('' if mode == 'local' else f' --mode {mode}')
    if shutil.which('claude') and (harbor or suffix == '.diff'):
        takes = _SECOND_AI_FOR_HARBOR if harbor else SECOND_AI
        return [f'Claude Code can write new ones {takes}: {command} --second-ai claude']
    if args.answers:  # They have just had some of somebody.
        return []
    return [f'To try new ones of somebody who has only the task: {command} --answers FOLDER']


def refuse_single_answers(
    env: Environment | MultiTurnEnvironment, target: str | Path, mode: str
) -> None:
    """Refuse an answer from a file or folder to *target*, loaded as *env*, if that is a multi-turn
    gym of the person's own, and say how to try one: in *mode*, or for ``auto`` where its build ran,
    unless that cannot grade it. Without a reference QA runs no controls, so such a gym gets no
    advice here.

    Raises:
        IncompatibleTaskError: That it takes none, and what to do.
    """
    library = Path(deepgym.__file__).resolve().parent
    folder = (folder_of(target) or library).resolve()  # A registered folder is a link.
    if folder.is_relative_to(library) or not getattr(env, 'reference_actions', None):
        return
    if mode == 'auto' and (built := build_of(folder)):
        mode = built.mode
    if mode in ('apple', 'docker', 'modal') and coding_episode(env):
        mode = 'e2b'  # Those have no separate user to run code that the solver wrote.
    gym = target if isinstance(target, Path) else folder
    command = f'deepgym qa {folder_argument(gym)} --mode {mode}'
    raise IncompatibleTaskError(only_controls(folder.name, gym, command))


def only_controls(name: str, gym: str | Path, command: str) -> str:
    """Why the multi-turn gym *name* in *gym* takes no answer from a file, and how to try one with
    the QA *command*."""
    return (
        f'{name} is a multi-turn gym, which takes answers only as controls. To try your own, '
        f'write {as_controls(gym)}, then run: {command}'
    )
