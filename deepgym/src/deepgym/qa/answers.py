"""Grade answers that somebody wrote without seeing the verifier.

Whoever writes a control knows what the verifier looks at. These answers come from outside, so they
show what it misses. But nobody has checked yet that their authors are right. Where one of them and
the verifier disagree, a person has to settle it, and until then QA cannot decide.

A folder holds one file for each answer, in the form of the reference. One that is named ``right``,
``right_1``, ``right_2_other_way`` and so on is meant as right, and any other as wrong.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from deepgym.models import SCORE_TOLERANCE, Environment, MultiTurnEnvironment, RunResult
from deepgym.qa.checks import solved
from deepgym.qa.evidence import as_evidence, first_line, short_why
from deepgym.qa.report import ANSWERS_CHECK, QACheck

if TYPE_CHECKING:
    from deepgym.core import DeepGym


_RIGHT = re.compile(r'right([_-]\d+([_-].*)?)?')
"""What an answer that is meant as right is named. Another name that begins so is refused: taken for
right, a wrong answer would earn its full marks without a word, and taken for wrong, a right one
would lose them so."""


class Answer(BaseModel):
    """One answer, and what its author means it to be."""

    model_config = ConfigDict(frozen=True)

    name: str
    """Its folder and its file, such as ``mine/off_by_one.diff``."""
    text: str

    @property
    def right(self) -> bool:
        """Whether its author means it as right."""
        return _RIGHT.fullmatch(PurePosixPath(self.name).stem) is not None


def answer_suffix(env: Environment | MultiTurnEnvironment) -> str:
    """How the file of an answer to *env* ends, as that of its reference does.

    Raises:
        ValueError: If a file cannot hold an answer to *env*.
    """
    path = env.reference_solution_path if isinstance(env, Environment) else None
    if path is None:
        raise ValueError(
            f'{env.name} takes no answers from a folder: they need an environment that grades a '
            'single answer and has a reference solution, which shows the form of one'
        )
    return path.suffix


def read_answers(folder: Path, suffix: str) -> list[Answer]:
    """The answers in *folder*, by name: its files that end with *suffix*.

    Raises:
        ValueError: If there is none, one cannot be read, or its name does not say how it is meant.
    """
    answers = []
    for path in sorted(folder.glob(f'[!.]*{suffix}')):
        try:
            text = path.read_text(encoding='utf-8')
        except (OSError, UnicodeDecodeError) as exc:
            why = exc.strerror if isinstance(exc, OSError) else 'it is not UTF-8 text'
            raise ValueError(f'{path} could not be read: {why}') from exc
        answer = Answer(name=f'{folder.name}/{path.name}', text=text)
        if path.stem.lower().startswith('right') and not answer.right:
            raise ValueError(
                f'{path} can be meant as right or as wrong. Name a right answer right, right_1, '
                'right_2_other_way and so on, and begin no other name with "right"'
            )
        answers.append(answer)
    if not answers:
        raise ValueError(f'{folder} holds no answer: a {suffix} file for each')
    return answers


def _shows_nothing(answer: Answer, run: RunResult) -> bool:
    """Whether *answer*, meant as wrong, earned its 0 in *run* by an error, before it passed a case:
    a patch that does not apply, say. A typo would count as caught by the verifier otherwise, and so
    would a hang, which can be the machine's. The 0 of a right answer is always a question."""
    failed = run.score <= SCORE_TOLERANCE and run.error_type is not None
    return failed and not answer.right and not any(case.passed for case in run.cases or ())


def _failure(run: RunResult) -> str:
    """What *run* ended with, in a line."""
    error = next((case.error for case in run.cases or () if case.error), run.output)
    return first_line(error) or f'{run.error_type}'


def answers_check(
    env: Environment | MultiTurnEnvironment, folders: Sequence[Path], dg: DeepGym
) -> QACheck:
    """Grade each answer in *folders* once, and name those where author and verifier disagree. That
    is never a failure: the answer may be the one that is wrong."""
    try:
        suffix = answer_suffix(env)
        answers = [answer for folder in folders for answer in read_answers(folder, suffix)]
    except ValueError as exc:
        return QACheck(name=ANSWERS_CHECK, status='inconclusive', details=str(exc))
    results = dg.run_batch(env, [answer.text for answer in answers]).results
    graded = {
        answer.name: as_evidence(result, must_pass=answer.right)
        for answer, result in zip(answers, results, strict=True)
    }
    settle, lost, idle, right, wrong = [], [], [], [], []
    for answer in answers:
        run = graded[answer.name]
        if not run.has_verdict:
            lost.append(f'{answer.name} ({short_why(run)})')
        elif _shows_nothing(answer, run):
            idle.append(f'{answer.name} ({_failure(run)})')
        elif solved(run) != answer.right:
            meant = 'right' if answer.right else 'wrong'
            why = f' ({_failure(run)})' if run.error_type else ''
            settle.append(f'{answer.name} is meant as {meant} and scored {run.score:g}{why}')
        elif answer.right:
            right.append(answer.name)
        else:
            wrong.append(f'{answer.name} scored {run.score:g}')
    said = [
        f'{len(named)} {what}: {", ".join(named)}'
        for what, named in (
            ('to settle, as the verifier does not see them as meant', settle),
            ('without a verdict', lost),
            ('that did not apply or run, which shows nothing', idle),
            ('meant as right, with full marks', right),
            ('meant as wrong, with less', wrong),
        )
        if named
    ]
    decided = (right or wrong) and not settle and not lost
    return QACheck(
        name=ANSWERS_CHECK,
        status='pass' if decided else 'inconclusive',
        details='; '.join(said),
        reason=None if decided else said[0],
        graded=graded,
    )
