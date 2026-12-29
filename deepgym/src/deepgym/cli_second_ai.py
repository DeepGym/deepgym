"""``deepgym qa ENV --second-ai claude``: let an AI that has not seen the verifier write answers."""

from __future__ import annotations

import argparse
import contextlib
from collections.abc import Callable
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from deepgym.cli_answers import answers_place, keep, kept, loaded
from deepgym.core import DeepGym
from deepgym.exceptions import ProviderUnavailableError
from deepgym.harbor.environment import HarborEnvironment
from deepgym.models import Environment
from deepgym.qa import QAOptions, run_qa
from deepgym.qa.answer_files import answer_suffix
from deepgym.qa.answer_inputs import Watch
from deepgym.qa.answer_questions import questions_beside
from deepgym.qa.answers import to_settle
from deepgym.qa.failed_cases import cases_beside
from deepgym.qa.outage import QAClient
from deepgym.qa.report import ANSWERS_CHECK, QAReport
from deepgym.registry import environment_dir

if TYPE_CHECKING:
    from deepgym.factory.second_ai_end import Written

_Say = Callable[[str], None]
_CLAUDE = 'claude'
_FIRST = (
    'QA runs once first. If that leaves nothing for you to do, Claude Code writes answers to '
    '{gym}, right ones and wrong ones, without seeing its {grader}. Its model provider then gets '
    '{given}.'
)


def named(model: str) -> str:
    """Check what ``--second-ai`` names: Claude Code with its usual model, or with another one.

    Raises:
        argparse.ArgumentTypeError: If it is neither ``claude`` nor the full name of a model of it.
    """
    if model != _CLAUDE and not model.startswith('claude-'):
        raise argparse.ArgumentTypeError(
            f'{model!r} is neither claude nor the full name of a model such as claude-sonnet-5-6'
        )
    return model


def ask(target: str | Path, model: str, dg: DeepGym, say: _Say, watch: Watch) -> list[str]:
    """Let a second AI, the *model* that :func:`named` let through, write answers to *target* and
    keep them, so that QA grades them now and each time from now on. Nothing is started if QA would
    not get to them: *say* tells why. *watch* is told what that first QA waits for. Return what to
    say once they are graded.

    Raises:
        ValueError: If *target* is neither a gym that takes patches nor a Harbor task at E2B.
        ProviderUnavailableError: If the second AI cannot start here, or no answer came of it.
    """
    # A tenth of a second that no other command has to wait for.
    from deepgym.factory.builder_start import NotReadyError

    def tell(said: str) -> None:
        with contextlib.suppress(OSError):  # Output that is gone must not cost an hour's answers.
            say(said)

    first_words, write_answers = _writer(target, model, dg)
    earlier = kept(target)
    for line in earlier.said:
        tell(line)
    tell(first_words)
    first = QAOptions(reruns=0, answers=earlier.folders, watch=watch)
    if why := _why_not(run_qa(target, QAClient(dg), first)):
        tell(f'No second AI was started: {why}')
        return []
    now = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H-%M-%SZ')
    place = answers_place(target).with_suffix('.second-ai') / now
    try:
        answers, after = write_answers(place, tell)
    except NotReadyError as exc:
        raise ProviderUnavailableError(str(exc)) from exc
    try:
        tell(keep(answers, target))
    except ValueError as exc:  # Such as a name that says neither right nor wrong.
        said = f'{exc}. Mend it there, and give {answers} with --answers'
        raise ProviderUnavailableError(said) from exc
    return after


def _writer(
    target: str | Path, model: str, dg: DeepGym
) -> tuple[str, Callable[[Path, _Say], Written]]:
    """What to say before *model* writes answers to *target*, and what lets it write them into a new
    folder.

    Raises:
        ValueError: As :func:`ask`.
    """
    env, usual = loaded(target), model == _CLAUDE
    if isinstance(env, HarborEnvironment):
        from deepgym.factory import second_ai_harbor

        answer_suffix(env)  # Refuses a task without a solution.
        if dg.backend != 'e2b':
            raise ValueError(
                'A second AI for a Harbor task works at E2B, and the scripts that it writes run '
                'there only. Add --mode e2b'
            )
        model = second_ai_harbor.MODEL if usual else model
        report = answers_place(target)
        private = (questions_beside(report), cases_beside(report))
        write = partial(second_ai_harbor.write_answers, dg, env, model, private)
        given = "the instruction, the solution and what it reads on the agents' machine"
        return _FIRST.format(gym=env.name, grader='tests', given=given), write
    from deepgym.factory import second_ai

    folder = target if isinstance(target, Path) else environment_dir(target)
    path = env.reference_solution_path if isinstance(env, Environment) else None
    if folder is None or path is None or path.suffix != '.diff':
        raise ValueError(
            f'{env.name} takes no patches. A second AI writes these, and scripts for a Harbor '
            'task, and nothing else yet'
        )
    write = partial(second_ai.write_answers, folder, env, '' if usual else model)
    given = 'the task, the files under repo/ and the fix, and nothing else of this environment'
    return _FIRST.format(gym=env.name, grader='verifier', given=given), write


def _why_not(first: QAReport) -> str:
    """Why a second AI would be of no use after the report *first*, or nothing."""
    waiting = [n for c in first.checks if c.name == ANSWERS_CHECK for n in to_settle(c)]
    if waiting:
        return f'these answers still wait for you to settle them: {", ".join(waiting)}'
    if first.outage:
        return f'QA cannot run here: {first.outage.why}'
    if first.status == 'fail':
        failed = ', '.join(check.name for check in first.checks if check.status == 'fail')
        return f'QA fails without one ({failed}). Repair that first'
    return ''
