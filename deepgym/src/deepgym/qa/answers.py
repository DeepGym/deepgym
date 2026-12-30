"""Grade answers that somebody wrote without seeing the verifier.

Whoever writes a control knows what the verifier looks at. These answers come from outside, so they
show what it misses. But nobody has checked yet that their authors are right. Where one of them and
the verifier disagree, a person has to settle it, and until then QA cannot decide.

How they lie in a folder, :mod:`deepgym.qa.answer_files` says.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

from deepgym.harbor.environment import HarborEnvironment
from deepgym.models import (
    CONTROLS_DIR,
    SCORE_TOLERANCE,
    Environment,
    MultiTurnEnvironment,
    RunResult,
    of_harbor,
)
from deepgym.qa import harbor_shows
from deepgym.qa.answer_files import Answer, answer_suffix, meant_right, read_answers
from deepgym.qa.answer_inputs import Shown, Watch, compare
from deepgym.qa.answer_questions import Question, breaks, questions
from deepgym.qa.checks import solved
from deepgym.qa.control_files import Control
from deepgym.qa.evidence import as_evidence, first_line, short_why
from deepgym.qa.harbor_tests import without_report
from deepgym.qa.report import ANSWERS_CHECK, QACheck, QAReport
from deepgym.qa.settled import Settled, word_on

if TYPE_CHECKING:
    from deepgym.core import DeepGym

_TO_SETTLE = 'to settle, as the verifier does not see them as meant'
_NO_MORE = 'This says nothing about new answers. After a repair, have some written.'


def _disputed(name: str, run: RunResult) -> bool:
    """Whether the verifier judged the answer *name* in *run* and does not see it as meant."""
    right = meant_right(name)
    return run.has_verdict and not shows_nothing(run, right=right) and solved(run) != right


def shows_nothing(run: RunResult, *, right: bool) -> bool:
    """Whether an answer that is not *right* earned its 0 in *run* by an error, before it got
    through a case: a patch that does not apply, say. A typo would count as caught by the verifier
    otherwise, and so would a hang, which can be the machine's. The 0 of a right answer is always a
    question. A Harbor task's report counts for nothing: some of its tests can pass for a script
    that did not run."""
    ended_badly = run.error_type is not None or run.truncated
    failed = run.score <= SCORE_TOLERANCE and ended_badly
    return failed and not right and not any(c.passed for c in without_report(run).cases or ())


def script_failure(run: RunResult) -> str | None:
    """How the script of an answer to a Harbor task failed in *run*, if it did. The tests ran all
    the same."""
    code = (run.metrics or {}).get('agent_exit_code', 0)
    if code is None:
        return 'its script was stopped at its time limit'
    return f'its script ended with exit {code}' if code else None


def failure(run: RunResult) -> str:
    """What *run* ended with, in a line for a report: so without what a Harbor task's tests say of
    a case, which can give them away."""
    if of_its_script := script_failure(run):
        return of_its_script
    cases = without_report(run).cases or ()
    error = next((case.error for case in cases if case.error), run.output)
    return first_line(error) or f'{run.error_type}'


def answers_check(
    env: Environment | MultiTurnEnvironment,
    folders: Sequence[Path],
    dg: DeepGym,
    controls: Sequence[Control] = (),
    watch: Watch = nullcontext,
) -> QACheck:
    """Grade each answer in *folders* once, and name those where author and verifier disagree. That
    is never a failure: the answer may be the one that is wrong. One that a person has settled is
    among the *controls* of *env* and graded there. *watch* is told of their inputs, which can take
    many minutes."""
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
    if away := [a for a in answers if a.said.only_at not in ('', dg.backend)]:
        only, names = away[0].said.only_at, ', '.join(answer.name for answer in away)
        said = f'none was graded, as {len(away)} may run with --mode {only} only: {names}'
        return QACheck(name=ANSWERS_CHECK, status='inconclusive', details=said)
    results = dg.run_batch(env, [answer.text for answer in answers]).results
    graded = {
        answer.name: as_evidence(result, must_pass=answer.right)
        for answer, result in zip(answers, results, strict=True)
    }
    disputed = [a for a in answers if _disputed(a.name, graded[a.name])]
    asked = {a.name: (a.input, a.text) for a in disputed if a.input}
    texts = {text for _, text in asked.values()}
    others = [c for c in controls if not (c.settled and c.answer in texts)]  # None of these again.
    known = _known(answers, graded, others, env.task)
    harbor = isinstance(env, HarborEnvironment)
    show = harbor_shows.compare if harbor else compare
    shown = show(env, dg, asked, known, watch)
    told: list[Question] = []
    settle: dict[str, str] = {}
    lost, idle, right, wrong = [], [], [], []
    for answer in answers:
        run = graded[answer.name]
        if not run.has_verdict:
            lost.append(f'{answer.name} ({short_why(run)})')
        elif shows_nothing(run, right=answer.right):
            idle.append(f'{answer.name} ({failure(run)})')
        elif _disputed(answer.name, run):
            meant = 'right' if answer.right else 'wrong'
            why = f' ({failure(run)})' if run.error_type else ''
            question = f'{answer.name} is meant as {meant} and scored {run.score:g}{why}'
            old = words.get(answer.name)
            told.append(_question(question, answer, run, env.task, shown.get(answer.name), old))
            if seen := shown.get(answer.name):
                question += f' ({seen.in_short})'
            if old:
                question += f' ({old.by} settled it as {old.word}, but {old.outdated})'
            settle[answer.name] = '\n      '.join([f'\n    {question}', *breaks(told[-1])])
        elif answer.right:
            right.append(answer.name)
        else:
            wrong.append(f'{answer.name} scored {run.score:g}')
    failed = 'with a failed script or no reward' if harbor else 'that did not apply or run'
    said = [
        f'{len(named)} {what}: {", ".join(named)}'
        for what, named in (
            (_TO_SETTLE, settle),
            ('without a verdict', lost),
            (f'{failed}, which shows nothing', idle),
            ('settled', settled),
            ('meant as right, with full marks', right),
            ('meant as wrong, with less', wrong),
        )
        if named
    ]
    decided = (settled or right or wrong) and not settle and not lost
    reason = None if decided else said[0]
    if settle:  # Each on a line of its own, with what is wrong with it.
        said[0] = f'{len(settle)} {_TO_SETTLE}:{"".join(settle.values())}'
    if decided:
        said.append(_NO_MORE)
    return QACheck(
        name=ANSWERS_CHECK,
        status='pass' if decided else 'inconclusive',
        details='\n  '.join(said),
        reason=reason,
        graded=graded,
        questions=questions(env.name or 'this environment', told),
    )


def _known(
    answers: Sequence[Answer],
    graded: Mapping[str, RunResult],
    controls: Sequence[Control],
    task: str,
) -> dict[str, str]:
    """The answers that an input is tried with too, by the name to show: the right ones among
    *answers* and *controls*, and those that a person settled as open."""
    known = {a.name: a.text for a in answers if a.right and solved(graded[a.name])}
    for control in controls:
        word = word_on(control.answer, task, [control])
        if control.kind == 'must_pass' or (control.kind == 'open' and word):
            by = f' (which {word.by} settled as {word.word})' if word else ''
            known[f'{CONTROLS_DIR}/{control.label}{by}'] = control.answer
    return known


def _question(
    title: str, answer: Answer, run: RunResult, task: str, shown: Shown | None, old: Settled | None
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
        printed=run.stderr if answer.right and of_harbor(run) else '',
        cases=any(not case.passed for case in run.cases or ()),
        shown=shown,
    )


def _plain(text: str) -> str:
    """*text* without its marks and line breaks, which whoever quotes it may leave out."""
    return ' '.join(re.sub(r'[*`"“”]', '', text).split()).rstrip('.')


def open_questions(report: QAReport) -> str | None:
    """What a person reads to settle the answers that *report* leaves open. None if it graded none
    of those that are kept, as in a mode that the environment does not run in: what an earlier run
    left open is so still."""
    checks = {check.name: check for check in report.checks}
    if report.outage or 'load' in checks:
        return None
    if ANSWERS_CHECK not in checks:
        return ''
    check = checks[ANSWERS_CHECK]
    graded = check.status == 'pass' or any(run.has_verdict for run in check.graded.values())
    return check.questions if graded else None


def to_settle(check: QACheck) -> list[str]:
    """The answers that *check*, of :func:`answers_check`, leaves for a person to settle."""
    return [name for name, run in check.graded.items() if _disputed(name, run)]
