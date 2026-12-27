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
from deepgym.qa.control_files import EXPECT, SETTLED, Control, ControlKind, read_controls

Word = Literal['wrong', 'right', 'open']
"""What a person can say of an answer. *open*: the task leaves it open, so nobody can tell."""
WORDS: tuple[Word, ...] = get_args(Word)
_KIND: dict[Word, ControlKind] = {'wrong': 'must_fail', 'right': 'must_pass', 'open': 'open'}
_WORD = {kind: word for word, kind in _KIND.items()}
_TASK = re.compile(r' \(task ([0-9a-f]{8})\): ')
"""In the line: which task the person had read, as a short digest of it."""


class Settled(BaseModel):
    """A person's word on an answer."""

    model_config = ConfigDict(frozen=True)

    word: Word
    by: str
    holds: bool
    """Whether the task is the one that the person had read. A line without its digest, written by
    hand, holds for any."""


def settle(folder: Path, name: str, text: str, task: str, word: Word, by: str, why: str) -> Path:
    """Make the answer *name* with *text* a control of the environment in *folder*, in the place of
    any earlier word on it. Return its file.

    Raises:
        ValueError: If *by* or *why* says nothing, a control there cannot be read, or the first line
            of *text* would be taken for one of a control's own.
        OSError: If the file cannot be written.
    """
    by, why = (' '.join(said.split()) for said in (by, why))
    if not (by and why):
        raise ValueError('--by and --why need a name and a reason')
    if text.startswith(EXPECT):
        raise ValueError(
            f'{name} begins with "{EXPECT}", which has a meaning in a control. Take '
            'that line out and give the folder again'
        )
    controls = folder / CONTROLS_DIR
    earlier = [c.label for c in read_controls(folder)[0] if c.settled and c.answer == text]
    file, mark = PurePosixPath(name), f'-{_digest(text)}'
    path = controls / _KIND[word] / f'{file.stem.removesuffix(mark)}{mark}{file.suffix}'
    path.parent.mkdir(parents=True, exist_ok=True)
    day = datetime.now(timezone.utc).date().isoformat()
    line = f'{SETTLED}{by} on {day} (task {_digest(task)}): {why}\n'
    write_atomically(path, line + text, mode=0o644)
    for label in earlier:
        if controls / label != path:
            (controls / label).unlink()
    return path


def word_on(text: str, task: str, controls: Sequence[Control]) -> Settled | None:
    """A person's word on the answer with *text* among *controls*, one that holds for *task* before
    any other."""
    words = [
        Settled(
            word=_WORD[control.kind],
            by=control.settled.partition(' on ')[0],
            holds=(read := _TASK.search(control.settled)) is None or read[1] == _digest(task),
        )
        for control in controls
        if control.settled and control.answer == text and control.kind in _WORD
    ]
    return max(words, key=lambda settled: settled.holds, default=None)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()[:8]
