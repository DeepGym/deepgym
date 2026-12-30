"""What ``deepgym qa ENV`` says last: what a person can do now."""

from __future__ import annotations

import argparse
import shlex
import shutil
from contextlib import suppress
from pathlib import Path

from deepgym.cli_answers import loaded
from deepgym.factory.approval import folder_argument
from deepgym.factory.build_ending import SECOND_AI
from deepgym.harbor.environment import HarborEnvironment
from deepgym.models import Environment, MultiTurnEnvironment
from deepgym.qa.answer_files import answer_suffix, meant_right
from deepgym.qa.answers import to_settle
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
    name = folder_argument(target) if isinstance(target, Path) else target
    steps = []
    if asked:
        meant = 'right' if meant_right(asked[0]) else 'wrong'
        command = f'deepgym settle {name} {shlex.quote(asked[0])} --as {meant} --by NAME --why TEXT'
        steps += [
            'If the verifier is mistaken, repair it and run QA again.',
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
