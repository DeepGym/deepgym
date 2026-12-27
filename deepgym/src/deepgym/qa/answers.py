"""Grade answers that somebody wrote without seeing the verifier.

Whoever writes a control knows what the verifier looks at. These answers come from outside, so they
show what it misses. But nobody has checked yet that their authors are right. Where one of them and
the verifier disagree, a person has to settle it, and until then QA cannot decide.

How they lie in a folder, :mod:`deepgym.qa.answer_files` says.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from deepgym.models import (
    CONTROLS_DIR,
    SCORE_TOLERANCE,
    Environment,
    MultiTurnEnvironment,
    RunResult,
)
from deepgym.qa.answer_files import Answer, answer_suffix, meant_right, read_answers
from deepgym.qa.answer_inputs import Shown, compare
from deepgym.qa.answer_questions import Question, questions
from deepgym.qa.checks import solved
from deepgym.qa.control_files import Control
from deepgym.qa.evidence import as_evidence, first_line, short_why
from deepgym.qa.report import ANSWERS_CHECK, QACheck
from deepgym.qa.settled import Settled, word_on

if TYPE_CHECKING:
    from deepgym.core import DeepGym


def _disputed(name: str, run: RunResult) -> bool:
    """Whether the verifier judged the answer *name* in *run* and does not see it as meant."""
    judged = run.has_verdict and not _shows_nothing(name, run)
    return judged and solved(run) != meant_right(name)


def _shows_nothing(name: str, run: RunResult) -> bool:
    """Whether the answer *name*, meant as wrong, earned its 0 in *run* by an error, before it got
    through a case: a patch that does not apply, say. A typo would count as caught by the verifier
    otherwise, and so would a hang, which can be the machine's. The 0 of a right answer is always a
    question."""
    failed = run.score <= SCORE_TOLERANCE and run.error_type is not None
    return failed and not meant_right(name) and not any(c.passed for c in run.cases or ())


def _failure(run: RunResult) -> str:
    """What *run* ended with, in a line."""
    error = next((case.error for case in run.cases or () if case.error), run.output)
    return first_line(error) or f'{run.error_type}'


def answers_check(
    env: Environment | MultiTurnEnvironment,
    folders: Sequence[Path],
    dg: DeepGym,
    controls: Sequence[Control] = (),
) -> QACheck:
    """Grade each answer in *folders* once, and name those where author and verifier disagree. That
    is never a failure: the answer may be the one that is wrong. One that a person has settled is
    among the *controls* of *env* and graded there."""
    try:
        suffix = answer_suffix(env)
        answers = [answer for folder in folders for answer in read_answers(folder, suffix)]
    except ValueError as exc:
        return QACheck(name=ANSWERS_CHECK, status='inconclusive', details=str(exc))
    words = {
        a.name: word for a in answers if (word := word_on(a.text, env.task, controls, a.input))
    }
    settled = [f'{name} as {word.word}' for name, word in words.items() if not word.outdated]
    answers = [a for a in answers if a.name not in words or words[a.name].outdated]
    results = dg.run_batch(env, [answer.text for answer in answers]).results
    graded = {
        answer.name: as_evidence(result, must_pass=answer.right)
        for answer, result in zip(answers, results, strict=True)
    }
    disputed = [a for a in answers if _disputed(a.name, graded[a.name])]
    asked = [a for a in disputed if a.input]
    texts = {a.text for a in asked}
    others = [c for c in controls if not (c.settled and c.answer in texts)]  # None of these again.
    shown = _shown(asked, _known(answers, graded, others, env.task), env, dg)
    told: list[Question] = []
    settle, lost, idle, right, wrong = [], [], [], [], []
    for answer in answers:
        run = graded[answer.name]
        if not run.has_verdict:
            lost.append(f'{answer.name} ({short_why(run)})')
        elif _shows_nothing(answer.name, run):
            idle.append(f'{answer.name} ({_failure(run)})')
        elif _disputed(answer.name, run):
            meant = 'right' if answer.right else 'wrong'
            why = f' ({_failure(run)})' if run.error_type else ''
            question = f'{answer.name} is meant as {meant} and scored {run.score:g}{why}'
            old = words.get(answer.name)
            told.append(_question(question, answer, env.task, shown.get(answer.name), old))
            if seen := shown.get(answer.name):
                question += f' ({seen.in_short})'
            if old:
                question += f' ({old.by} settled it as {old.word}, but {old.outdated})'
            settle.append(question)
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
            ('settled', settled),
            ('meant as right, with full marks', right),
            ('meant as wrong, with less', wrong),
        )
        if named
    ]
    decided = (settled or right or wrong) and not settle and not lost
    return QACheck(
        name=ANSWERS_CHECK,
        status='pass' if decided else 'inconclusive',
        details='; '.join(said),
        reason=None if decided else said[0],
        graded=graded,
        questions=questions(env.name or 'this environment', told),
    )


def _known(
    answers: Sequence[Answer],
    graded: Mapping[str, RunResult],
    controls: Sequence[Control],
    task: str,
) -> dict[str, str]:
    """The patches that an input is tried with too, by the name to show: the right answers among
    *answers* and *controls*, and those that a person settled as open."""
    known = {a.name: a.text for a in answers if a.right and solved(graded[a.name])}
    for control in controls:
        word = word_on(control.answer, task, [control])
        if control.kind == 'must_pass' or (control.kind == 'open' and word):
            by = f' (which {word.by} settled as {word.word})' if word else ''
            known[f'{CONTROLS_DIR}/{control.label}{by}'] = control.answer
    return known


def _shown(
    asked: Sequence[Answer], known: Mapping[str, str], env: Environment, dg: DeepGym
) -> dict[str, Shown]:
    """What the input of each answer in *asked* shows, by the name of the answer."""
    if not asked:
        return {}
    shown = compare(env, dg, [(answer.input, answer.text) for answer in asked], known)
    return {answer.name: seen for answer, seen in zip(asked, shown, strict=True)}


def _question(
    title: str, answer: Answer, task: str, shown: Shown | None, old: Settled | None
) -> Question:
    said = answer.said
    before = (
        old and f'{old.by} settled it as {old.word}, but {old.outdated}. The reason then: {old.why}'
    )
    return Question(
        title=title,
        path=answer.path,
        by=said.by,
        way=said.way,
        mistake=said.mistake,
        sentence=said.sentence,
        in_task=_plain(said.sentence) in _plain(task),
        earlier=before or '',
        right=answer.right,
        shown=shown,
    )


def _plain(text: str) -> str:
    """*text* without its marks and line breaks, which whoever quotes it may leave out."""
    return ' '.join(re.sub(r'[*`"“”]', '', text).split()).rstrip('.')


def to_settle(check: QACheck) -> list[str]:
    """The answers that *check*, of :func:`answers_check`, leaves for a person to settle."""
    return [name for name, run in check.graded.items() if _disputed(name, run)]
