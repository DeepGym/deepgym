"""What a change of an environment did to the answers that are known.

Whoever repairs a verifier wants to see three things: a wrong answer that had full marks has less
now, no right one lost its own, and no case is gone. So a run of QA can be held against an earlier
one. It goes by the text of an answer and not by its name, as a settled answer goes on as a control
under another.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Container, Mapping, Sequence
from functools import partial
from typing import Literal, NamedTuple, get_args

from pydantic import AwareDatetime, BaseModel, ConfigDict

from deepgym.case_text import some, written_out
from deepgym.models import RunResult
from deepgym.qa.answer_files import Answer
from deepgym.qa.answers import shows_nothing
from deepgym.qa.checks import solved
from deepgym.qa.control_files import Control
from deepgym.qa.evidence import sandbox_failed
from deepgym.qa.report import ANSWERS_CHECK, CONTROLS_CHECK, QAReport

Mark = Literal['none', 'less', 'full']
"""What an answer got, from the worst to the best. *none*: it has no verdict, or it is a wrong one
that the verifier broke on or that did not end, which says nothing of what the verifier knows."""
_ORDER: tuple[Mark, ...] = get_args(Mark)
_NUMBERED = re.compile(r'\D*\d+')
"""The id of a case that has no name of its own, such as ``case_12``. A new case can have the number
of one that is gone, so such cases go by their inputs."""
_INPUTS_GONE = 'that are gone from the numbered cases, or have another text there now'
UNSTEADY = (
    'The numbered cases name other inputs from run to run, so nobody can say whether one is gone'
)


class Known(NamedTuple):
    """An answer that QA grades."""

    check: str
    """The check that grades it."""
    name: str
    """What that check calls it."""
    text: str
    right: bool
    """Whether it does what the task says, by the word of whoever wrote or settled it."""


class Marks(BaseModel):
    """What a run of QA gave the answers that it graded."""

    model_config = ConfigDict(frozen=True)

    at: AwareDatetime
    files: dict[str, str]
    """What the grades hang on: a digest of each file of the environment, but for its controls."""
    cases: list[str] | None
    """The ids of the cases: empty if the verifier names none, None if the reference did not pass.
    They are those of the reference: a verifier can stop at the first case that fails, and only the
    reference is sure to come to the last."""
    inputs: dict[str, int] = {}
    """How often those that have only a number try each input, by the text that names it."""
    unsteady: bool = False
    """Whether another answer met other inputs there. So it is if they are drawn without a seed, or
    named with what the answer gave: then nobody can say which of them a change has lost."""
    got: dict[str, Mark]
    """What each answer got, by a digest of its text."""
    names: dict[str, str]
    """What each of them was called."""
    asked: list[str] = []
    """The settled answers that the last run asked about, by a digest of their texts."""
    of_original: bool = False
    """Whether the environment is a repaired copy, and these are the marks of the one that it was
    made from. They stay until the repair costs nothing, and QA of the copy fails until then."""


class Change(BaseModel):
    """What is different in a later run."""

    model_config = ConfigDict(frozen=True)

    since: AwareDatetime
    files: list[str]
    """What was changed, added or taken away, but for controls."""
    more: int
    """How many cases are new."""
    gone: list[str]
    """The cases that are not there any more."""
    untried: dict[str, int]
    """The inputs that no case with only a number names any more, and how many times less. *gone* is
    silent on such cases then: a number alone does not tell which input it was."""
    unsteady: bool
    """Whether nobody can say that, by the marks from before."""
    closed: list[str]
    """The wrong answers that had full marks and have less now."""
    still: list[str]
    """The wrong ones that have full marks as before."""
    paid: list[str]
    """The wrong ones that have full marks now and had not."""
    unjudged: list[str]
    """The wrong ones that the verifier judged before and breaks on now, or that do not end."""
    won: list[str]
    """The right ones that have full marks now and had not."""
    refused: list[str]
    """The right ones that have less as before."""
    lost: list[str]
    """The right ones that had full marks and have not now, for whatever reason."""
    kept: int
    """How many right ones have full marks as before."""
    missing: list[str]
    """The answers and controls that were graded before and are not there any more: each was changed
    or taken out."""


def known_answers(answers: Sequence[Answer], controls: Sequence[Control]) -> list[Known]:
    """The *answers* and *controls* of an environment, but for controls that are open: nobody can
    tell whether they are right. A control's word on an answer counts, and so it comes last."""
    return [
        *(Known(ANSWERS_CHECK, a.name, a.text, a.right) for a in answers),
        *(
            Known(CONTROLS_CHECK, c.label, c.answer, c.kind == 'must_pass')
            for c in controls
            if c.kind != 'open'
        ),
    ]


def mark(run: RunResult, *, right: bool) -> Mark:
    """What *run* gave an answer that is *right*, or is not."""
    if not run.has_verdict or shows_nothing(run, right=right):
        return 'none'
    return 'full' if solved(run) else 'less'


def marks(report: QAReport, files: Mapping[str, str], known: Sequence[Known]) -> Marks:
    """What *report* gave the *known* answers, in an environment with those *files*. One whose
    sandbox failed is left out, as if QA had not come to it."""
    graded = {check.name: check.graded for check in report.checks}
    reference = graded.get('reference_passes', {}).get('reference')
    whole = reference is not None and mark(reference, right=True) == 'full'
    inputs = _inputs(reference) if whole else Counter()
    others = (run for check in report.checks for run in check.graded.values())
    runs = [
        (answer, run)
        for answer in known
        if (run := graded.get(answer.check, {}).get(answer.name)) is not None
        and not sandbox_failed(run)
    ]
    return Marks(
        at=report.created_at,
        files=dict(files),
        cases=sorted({case.id for case in reference.cases or () if case.id}) if whole else None,
        inputs=inputs,
        unsteady=whole and not all(_inputs(run) <= inputs for run in others),
        got={_digest(answer.text): mark(run, right=answer.right) for answer, run in runs},
        names={_digest(answer.text): answer.name for answer, _ in runs},
    )


def renewed(before: Marks, now: Marks, *, passed: bool) -> Marks:
    """What to hold the next change against, after a run with the marks *now*: the last run before
    a change, and after it the first one that *passed*."""
    if before.files == now.files:
        # One verifier gave them all. A busy machine can cost an answer its marks: the best counts.
        best = now.got | before.got
        for digest, got in now.got.items():
            best[digest] = max(best[digest], got, key=_ORDER.index)
        names = before.names | now.names
        update = {'got': best, 'names': names, 'of_original': before.of_original}
        if now.cases is None:
            update |= {name: getattr(before, name) for name in ('cases', 'inputs', 'unsteady')}
        return now.model_copy(update=update)
    if passed:
        return now
    # Else only answers that have come since: this one is the first verifier to grade them.
    more = {'got': now.got | before.got, 'names': now.names | before.names}
    return before.model_copy(update=more)


def asking(marks: Marks, answers: Sequence[str]) -> Marks:
    """*marks* after a run that asked about these *answers*, by their texts, and no others."""
    return marks.model_copy(update={'asked': [*map(_digest, answers)]})


def forgotten(before: Marks, answers: Sequence[str]) -> Marks:
    """*before* without what it gave those of these *answers*, by their texts, that were asked
    about."""
    gone = {*map(_digest, answers)} & {*before.asked}
    got = {digest: mark for digest, mark in before.got.items() if digest not in gone}
    return before.model_copy(update={'got': got})


def differing(before: Mapping[str, str], now: Mapping[str, str]) -> list[str]:
    """The files that were changed, added or taken away between two looks at their digests."""
    return sorted({name for name, _ in {*before.items()} ^ {*now.items()}})


def change(
    before: Marks, now: Marks, known: Sequence[Known], left_open: Sequence[str] = ()
) -> Change:
    """What is different *now*. Of two *known* answers with one text the last counts. *left_open*
    are the texts of those that are there too and that nobody grades."""
    named = {_digest(answer.text): answer for answer in known}
    both = [(named[d], before.got[d], got) for d, got in now.got.items() if d in before.got]

    def went(right: bool, had: set[Mark], has: set[Mark]) -> list[str]:
        """The answers that are *right*, or are not, and went from one mark of *had* to one of
        *has*."""
        return [a.name for a, old, new in both if a.right == right and old in had and new in has]

    of_wrong, of_right = partial(went, False), partial(went, True)
    full: set[Mark] = {'full'}
    rest = {*_ORDER} - full
    there = {*named, *map(_digest, left_open)}
    # Without a reference that passes nobody knows the cases of a verifier.
    unknown = before.cases is None or now.cases is None
    old, new = (set() if unknown else {*(run.cases or ())} for run in (before, now))
    lost = Counter(before.inputs) - Counter(now.inputs)
    untried = {} if unknown or before.unsteady else dict(lost)
    return Change(
        since=before.at,
        files=differing(before.files, now.files),
        more=len(new - old),
        gone=sorted(c for c in old - new if not (untried and _NUMBERED.fullmatch(c))),
        untried=untried,
        unsteady=before.unsteady,
        closed=of_wrong(full, {'less'}),
        still=of_wrong(full, full),
        paid=of_wrong(rest, full),
        unjudged=of_wrong({'full', 'less'}, {'none'}),
        won=of_right(rest, full),
        refused=of_right(rest, rest),
        lost=of_right(full, rest),
        kept=len(of_right(full, full)),
        missing=[before.names[digest] for digest in before.got if digest not in there],
    )


def cost(made: Change, besides: Container[str] = ()) -> list[str]:
    """What no repair of a verifier may cost and the change that was *made* did. The answers in
    *besides* are left out where the verifier breaks: of those it is said elsewhere."""
    harm = [
        f'{what}: {", ".join(map(written_out, names))}'
        for what, names in (
            ('right answers that lost their full marks', made.lost),
            ('wrong answers that get full marks now', made.paid),
            (
                'wrong answers on which the verifier breaks now, or that do not end',
                [name for name in made.unjudged if name not in besides],
            ),
            ('answers that are not there any more, or were changed', made.missing),
        )
        if names
    ]
    if made.untried:
        harm.append(f'inputs {_INPUTS_GONE}: {_such(made.untried)}')
    if made.gone:
        harm.append(f'cases that are gone: {some(made.gone)}')
    if made.untried or made.gone:
        harm[-1] += '. Keep the old cases as they are, and add new ones beside them'
    return harm


def told(made: Change) -> list[str]:
    """What to say of the change that was *made*."""
    more = f'. New cases: {made.more}' if made.more else ''
    return [
        f'Since {made.since:%Y-%m-%d %H:%M %Z} this has changed: {some(made.files)}{more}',
        *(
            f'{what}: {", ".join(map(written_out, names))}'
            for what, names in (
                ('Wrong answers that had full marks and have less now', made.closed),
                ('Right answers that had less and have full marks now', made.won),
                ('Right answers that still have less than full marks', made.refused),
                ('Wrong answers that still have full marks', made.still),
                ('Wrong answers that had less and have full marks now', made.paid),
                (
                    'Wrong answers that are not judged any more, as the verifier breaks on them or '
                    'they do not end',
                    made.unjudged,
                ),
                ('Right answers that lost their full marks', made.lost),
                ('Answers that are not there any more, or were changed', made.missing),
            )
            if names
        ),
        *([f'Right answers that still have full marks: {made.kept}'] if made.kept else []),
        *([f'Inputs {_INPUTS_GONE}: {_such(made.untried)}'] if made.untried else []),
        *([f'Cases that are gone: {some(made.gone)}'] if made.gone else []),
        *([UNSTEADY] if made.unsteady else []),
    ]


def _such(lost: Mapping[str, int]) -> str:
    """How many inputs are *lost*, and one of them."""
    return f'{sum(lost.values())}, such as {written_out(next(iter(lost)))}'


def _inputs(run: RunResult) -> Counter[str]:
    """The inputs of the cases of *run* that have only a number."""
    cases = run.cases or ()
    return Counter(c.input_summary for c in cases if c.input_summary and _NUMBERED.fullmatch(c.id))


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()
