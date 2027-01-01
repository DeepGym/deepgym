"""Settle what an answer is, where its author and the verifier disagree (:mod:`deepgym.qa.answers`).

The last word is a file. The answer goes into one of the folders of ``controls/`` with a first line
on who settled it, when and why, and is a control like any other from then on. So whoever gets the
environment gets these decisions with it. Only that line makes a control a person's word: whoever
wrote the environment, an agent perhaps, wrote the other controls as well.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict

from deepgym.file_writing import write_atomically
from deepgym.models import CONTROLS_DIR
from deepgym.qa.answer_files import Answer
from deepgym.qa.control_files import (
    EXPECT,
    SETTLED,
    Control,
    ControlKind,
    input_beside,
    read_controls,
)

Word = Literal['wrong', 'right', 'open']
"""What a person can say of an answer. *open*: the task leaves it open, so nobody can tell."""
WORDS: tuple[Word, ...] = get_args(Word)
_KIND: dict[Word, ControlKind] = {'wrong': 'must_fail', 'right': 'must_pass', 'open': 'open'}
_WORD = {kind: word for word, kind in _KIND.items()}
_SEEN = re.compile(r' \(task ([0-9a-f]{8})((?:, input [0-9a-f]{8})*)[,)]')
"""In the line: which task the person had read and which inputs, each as a short digest."""
_AUTHOR = re.compile(r', written by (.*?)\): ')
"""Behind that: who wrote the answer, if anybody knew."""


class Settled(BaseModel):
    """A person's word on an answer."""

    model_config = ConfigDict(frozen=True)

    word: Word
    by: str
    why: str = ''
    outdated: str = ''
    """What has changed since, so that it does not hold any more. A line that somebody wrote by hand
    does not say what they had seen, and holds."""


def check_word(answers: Sequence[Answer], by: str, why: str) -> None:
    """Raise what :func:`settle` would for one of the *answers*, before any of them is settled."""
    if not (by.split() and why.split()):
        raise ValueError('--by and --why need a name and a reason')
    for answer in answers:
        if answer.text.startswith(EXPECT):
            raise ValueError(
                f'{answer.name} begins with "{EXPECT}", which has a meaning in a control. Take '
                'that line out, and give the answer in a folder to deepgym qa --answers'
            )


def settle(folder: Path, answer: Answer, task: str, word: Word, by: str, why: str) -> Path:
    """Make *answer* a control of the environment in *folder*, in the place of any earlier word on
    it, with its input beside it if it has one and is not right, so that there is a mistake to show.
    The person had read *task* and that input, beside those that an earlier word names: two people
    can hand in one answer, each with an input. The last one goes with the environment. Return the
    control's file.

    Raises:
        ValueError: If *by* or *why* says nothing, a control there cannot be read, or the first line
            of *answer* would be taken for one of a control's own.
        OSError: If the file cannot be written.
    """
    check_word([answer], by, why)
    by, why = (' '.join(said.split()) for said in (by, why))
    controls = folder / CONTROLS_DIR
    held = [c for c in read_controls(folder)[0] if c.settled and c.answer == answer.text]
    file, mark = PurePosixPath(answer.name), f'-{_digest(answer.text)}'
    path = controls / _KIND[word] / f'{file.stem.removesuffix(mark)}{mark}{file.suffix}'
    path.parent.mkdir(parents=True, exist_ok=True)
    day = datetime.now(timezone.utc).date().isoformat()
    lines = [seen for c in held if (seen := _SEEN.search(c.settled))]
    before = [seen[2].split(', ')[1:] for seen in lines if seen[1] == _digest(task)]
    inputs = [*sum(before, []), *([f'input {_digest(answer.input)}'] if answer.input else [])]
    seen = [f'task {_digest(task)}', *dict.fromkeys(inputs)]
    # Settled again by the control's name, only the earlier line knows who wrote it.
    known = [found[1] for c in held if (found := _AUTHOR.search(c.settled))]
    if author := ' '.join(answer.said.by.split()) or next(iter(known), ''):
        # Behind the digests, so that no name can pass for one, and without a ": ", which would end
        # it there for whoever reads the line.
        seen.append(f'written by {re.sub(":+ ", " ", author)}')
    line = f'{SETTLED}{by} on {day} ({", ".join(seen)}): {why}\n'
    write_atomically(path, line + answer.text, mode=0o644)
    shown = answer.input or next((c.input for c in held if c.input), '')
    if shown and word != 'right':  # DeepGym 0.8.22 would take it for a control that has to pass.
        write_atomically(input_beside(path), shown, mode=0o644)
    for control in held:
        part = control.worth and control.worth.low < 1
        if word == 'wrong' and (part or control.kind == 'must_zero'):
            continue  # Somebody moved it there, where it says the same and more.
        if (old := controls / control.label) != path:
            if control.input:  # First, as without its patch it would be a control of its own.
                input_beside(old).unlink()
            old.unlink()
    return path


def word_on(
    text: str, task: str, controls: Sequence[Control], input: str | None = None
) -> Settled | None:
    """A person's word on the answer with *text* among *controls*, one that holds before any other.
    It holds for the *task* and the *input* that they had seen. An answer that is wrong stays so
    with any other input, and None or an empty one shows nothing new."""
    words = [
        Settled(
            word=_WORD[control.kind],
            by=control.settled.partition(' on ')[0],
            why=control.settled.partition(': ')[2],
            outdated=_outdated(
                control.settled, task, None if control.kind == 'must_fail' else input
            ),
        )
        for control in controls
        if control.settled and control.answer == text and control.kind in _WORD
    ]
    return min(words, key=lambda settled: bool(settled.outdated), default=None)


def _outdated(line: str, task: str, input: str | None) -> str:
    seen = _SEEN.search(line)
    if seen and seen[1] != _digest(task):
        return 'the task has changed since'
    if seen and input and f'input {_digest(input)}' not in seen[2]:
        return 'not with this input'
    return ''


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()[:8]
