"""What a person needs to settle an answer that the verifier does not see as it was meant.

The report names such an answer in a line. The evidence is a file of its own beside it, as the list
of failed cases is: what is wrong with the answer by the word of whoever wrote it, what its input
prints with the fix, with the answer and with every other answer that is known, and what a Harbor
task's tests printed.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator, Sequence
from difflib import unified_diff
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from deepgym.case_text import written_out
from deepgym.file_writing import write_atomically
from deepgym.qa.answer_files import Said
from deepgym.qa.answer_inputs import ANSWER, FIX, OLD, Meaning, Shown
from deepgym.qa.control_files import input_beside
from deepgym.traces.redacted import redact_error

QUESTIONS = 'What to settle, with what is known of each answer'
"""What ``deepgym qa`` prints before the path of the file."""

_AT_LENGTH: dict[Meaning, str] = {
    'nothing': 'So this input does not show what is wrong with the answer.',
    'against': 'This answer does here what the fix does, and another right answer does not. Look '
    'at the fix: it may break the task. Or the other answer is not right after all, or the task '
    'leaves this open.',
    'unclear': 'So this input shows nothing here.',
    'alone': 'No other right answer is known that could tell more.',
    'hole': 'Only this answer differs, so it looks like a hole in the verifier.',
    'changed': 'The fix changed this, and only this answer does not do it. It is a hole in the '
    'verifier if the task asks for it.',
    'fix': 'The other right answers agree with each other and not with the fix. Look at the fix.',
    'question': 'Another right answer differs from the fix as well. So the task may leave it open, '
    'or that answer is not right either.',
}
_NO_PROCESS = (
    'On a Mac, --mode local lets no input start a process. If this one does, try --mode docker.'
)


class Question(BaseModel):
    """An answer to settle, and what is known of it."""

    model_config = ConfigDict(frozen=True)

    title: str
    """How it was meant and what it scored."""
    path: Path
    by: str = ''
    way: str = ''
    mistake: str = ''
    sentence: str = ''
    """The sentence of the task that it breaks, by the word of whoever wrote it."""
    in_task: bool = False
    """Whether that sentence stands in the task."""
    earlier: str = ''
    """What a person said of it before, and why that does not hold any more."""
    printed: str = ''
    """All that was printed when a Harbor task's tests graded one that was meant as right, as they
    may name no case. It can give the tests away, so it is for whoever owns the task alone."""
    cases: bool = False
    """Whether the verifier names a case that it failed."""
    shown: Shown | None = None


def questions(gym: str, asked: Sequence[Question]) -> str:
    """The text for a person who settles the answers in *asked*. Empty if there is none."""
    if not asked:
        return ''
    head = (
        f'# To settle for {written_out(gym)}\n\n'
        'The verifier does not see these answers as they were meant. Find out who is mistaken. '
        'Then repair the verifier, or say with `deepgym settle` that the answer is wrong, right, '
        'or left open by the task.\n'
    )
    return redact_error('\n'.join([head, *('\n'.join(_told(one)) + '\n' for one in asked)]))


def _told(one: Question) -> Iterator[str]:
    yield f'## {written_out(one.title)}\n'
    by = f'by {_line(one.by) or "its author"}'
    if one.way:
        yield f'How it does it, {by}: {_line(one.way)}'
    yield from breaks(one)
    if one.earlier:
        yield _line(one.earlier)
    if one.printed:
        yield 'What was printed when it was graded:\n'
        yield from (f'    {written_out(line)}' for line in one.printed.splitlines())
        yield ''
    if one.cases:
        yield 'The cases that it failed, each with the reason, are beside this file, in .cases.txt.'
    if one.shown:
        yield from _evidence(one.shown)
    yield f'The answer: {one.path}'
    if one.shown:
        yield f'{one.shown.told("Its input")}: {input_beside(one.path)}'


def breaks(one: Question) -> Iterator[str]:
    """What is wrong with the answer of *one*, by the word of whoever wrote it."""
    return mistake(one, '' if one.in_task else ', though it is not there word for word')


def mistake(said: Said | Question, but: str = '') -> Iterator[str]:
    """What the author of a wrong answer says is wrong with it, and *but* on the sentence."""
    by = f'by {_line(said.by) or "its author"}'
    if said.mistake:
        yield f'What is wrong with it, {by}: {_line(said.mistake)}'
    if said.sentence:
        sentence = f'"{_line(said.sentence)}"'
        yield f'The sentence of the task that it breaks, {by}{but}: {sentence}'


def _line(text: str) -> str:
    return written_out(' '.join(text.split()))


def printed(shown: Shown) -> Iterator[str]:
    """What an input that ran prints with the fix and with the answer, whole."""
    fix, answer = shown.printed[FIX], shown.printed[ANSWER]
    # Not splitlines: two outputs can differ in their line ends alone. And every line is shown.
    fixed, answered = fix.text.split('\n'), answer.text.split('\n')
    changed = [*unified_diff(fixed, answered, lineterm='', n=len(fixed))][3:]
    if changed:
        yield shown.told('Its input prints this, with the fix (-) and with the answer (+):\n')
        yield from (f'    {line[0]} {written_out(line[1:])}' for line in changed)
        yield ''
    else:
        yield shown.told('Its input prints this, with the fix and with the answer:\n')
        yield from (f'      {written_out(line)}' for line in fixed)
        yield ''
    if not (fix.steady and answer.steady):
        yield 'It prints something else from run to run.'


def _evidence(shown: Shown) -> Iterator[str]:
    if shown.problem:
        why = f'{shown.told("Its input")} gave no result: {written_out(shown.problem)}'
        yield f'{why}. {shown.told(_AT_LENGTH["unclear"])}'
        return
    yield from printed(shown)
    fix, answer = shown.printed[FIX], shown.printed[ANSWER]
    groups: dict[str, list[str]] = {}
    for name, seen in shown.printed.items():
        if name not in (FIX, ANSWER):
            like = 'Prints the same as the fix' if seen == fix else 'Prints the same as this answer'
            like = like if seen in (fix, answer) else 'Prints something else'
            name = shown.told('the code before the fix') if name == OLD else name
            groups.setdefault(shown.told(like), []).append(name)
    for like, names in groups.items():
        yield f'{like}: {", ".join(map(written_out, names))}.'
    yield shown.told(_AT_LENGTH[shown.meaning])
    if shown.meaning in ('nothing', 'unclear') and sys.platform == 'darwin' and not shown.by_script:
        yield _NO_PROCESS


def questions_beside(report: Path) -> Path:
    """The file for :func:`write_questions` beside the saved *report*."""
    return report.with_suffix('.questions.txt')


def write_questions(text: str, report: Path) -> Path | None:
    """Write *text*, of :func:`questions`, beside the saved *report* and return where. If it is
    empty, the file of an earlier run goes."""
    path = questions_beside(report)
    if text:
        write_atomically(path, text)
        return path
    path.unlink(missing_ok=True)
    return None
