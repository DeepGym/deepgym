"""``deepgym qa ENV --second-ai claude``: let an AI that has not seen the verifier write answers."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from deepgym.cli_answers import answers_place, keep, kept
from deepgym.core import DeepGym
from deepgym.exceptions import ProviderUnavailableError
from deepgym.models import Environment
from deepgym.qa import QAOptions, run_qa
from deepgym.qa.answer_inputs import Watch
from deepgym.qa.answers import to_settle
from deepgym.qa.outage import QAClient
from deepgym.qa.report import ANSWERS_CHECK, QAReport
from deepgym.registry import environment_dir, load_environment, load_environment_dir

SECOND_AIS = ('claude',)
_FIRST = (
    'QA runs once first. If that leaves nothing for you to do, Claude Code writes answers to '
    '{gym}, right ones and wrong ones, without seeing its verifier. Its model provider then gets '
    'the task, the files under repo/ and the fix, and nothing else of this environment.'
)


def ask(target: str | Path, dg: DeepGym, say: Callable[[str], None], watch: Watch) -> list[str]:
    """Let a second AI write answers to *target* and keep them, so that QA grades them now and each
    time from now on. Nothing is started if QA would not get to them: *say* tells why. *watch* is
    told what that first QA waits for. Return what to say once they are graded.

    Raises:
        ValueError: If *target* is no gym that takes patches.
        ProviderUnavailableError: If the second AI cannot start here, or no answer came of it.
    """
    # A tenth of a second that no other command has to wait for.
    from deepgym.factory.builder_start import NotReadyError
    from deepgym.factory.second_ai import write_answers

    def tell(said: str) -> None:
        with contextlib.suppress(OSError):  # Output that is gone must not cost an hour's answers.
            say(said)

    env = load_environment_dir(target) if isinstance(target, Path) else load_environment(target)
    folder = target if isinstance(target, Path) else environment_dir(target)
    path = env.reference_solution_path if isinstance(env, Environment) else None
    if folder is None or path is None or path.suffix != '.diff':
        raise ValueError(f'{env.name} takes no patches, and a second AI writes nothing else yet')
    earlier = kept(target)
    for line in earlier.said:
        tell(line)
    tell(_FIRST.format(gym=env.name))
    first = QAOptions(reruns=0, answers=earlier.folders, watch=watch)
    if why := _why_not(run_qa(target, QAClient(dg), first)):
        tell(f'No second AI was started: {why}')
        return []
    now = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H-%M-%SZ')
    place = answers_place(target).with_suffix('.second-ai') / now
    try:
        answers, after = write_answers(folder, env, place, tell)
    except NotReadyError as exc:
        raise ProviderUnavailableError(str(exc)) from exc
    try:
        tell(keep(answers, target))
    except ValueError as exc:  # Such as a name that says neither right nor wrong.
        said = f'{exc}. Mend it there, and give {answers} with --answers'
        raise ProviderUnavailableError(said) from exc
    return after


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
