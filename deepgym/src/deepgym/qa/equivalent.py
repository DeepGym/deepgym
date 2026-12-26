"""Mutants an environment's author marked as equivalent: they behave like the reference.

No verifier can fail such a mutant (a slot added to a table that nothing reads, say), so
it does not count against the mutation check. Marks live beside the verifier in
equivalent_mutants.json, one for each mutant, by the id the report gives it (see
:attr:`~deepgym.qa.mutants.Mutant.id`), with the reason it is equivalent::

    {"3f9a1c2b7d4e": "dp gets a slot past dp[amount], and nothing reads it"}
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from deepgym.json_reading import _unique_keys, read_json
from deepgym.models import Environment

if TYPE_CHECKING:
    from deepgym.qa.mutants import Mutant

EQUIVALENT_FILE = 'equivalent_mutants.json'
HOW_TO_MARK = (
    f'if one behaves like the reference, put its id in `{EQUIVALENT_FILE}` with the reason'
)
"""What the report says after the mutants that survived."""


def equivalent_marks(env: Environment) -> dict[str, str]:
    """The reason for each mutant marked beside *env*'s verifier, by id; none without a file.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If it is not a JSON object that gives each id a one-line reason.
    """
    if env.verifier_path is None:
        return {}
    path = env.verifier_path.parent / EQUIVALENT_FILE
    if not path.is_file():
        return {}
    marks = read_json(path.read_text(encoding='utf-8'), object_pairs_hook=_unique_keys)
    if isinstance(marks, dict) and all(
        isinstance(reason, str) and len(reason.strip().splitlines()) == 1
        for reason in marks.values()
    ):
        return {key: reason.strip() for key, reason in marks.items()}
    raise ValueError('must be a JSON object that gives each mutant id a one-line reason')


def mark_notes(
    marks: Mapping[str, str],
    found: Sequence[Mutant],
    marked: Sequence[Mutant],
    killed: Sequence[Mutant],
    differing: Sequence[Mutant],
) -> list[str]:
    """What the report says of *marks*: the stale ones, for a mutant the verifier *killed* or for
    no mutant of *found*, those for which a case shows another result than for the reference, or
    whose cases cannot be compared (*differing*), and last, each on a line of its own with its
    reason, the mutants they excuse (*marked*, which survived)."""
    notes = []
    missing = sorted(marks.keys() - {mutant.id for mutant in found})
    stale = [f'{mutant.label} (killed)' for mutant in killed]
    stale += [f'{key} (not among these mutants)' for key in missing]
    if stale:
        notes.append(f'stale marks in `{EQUIVALENT_FILE}`: ' + '; '.join(stale))
    if differing:
        labels = '; '.join(mutant.label for mutant in differing)
        notes.append(
            'marked, though a case shows another result than for the reference, or its cases '
            f'cannot be compared: {labels}'
        )
    if marked:
        are, they, reasons = (
            ('is', "it doesn't", 'Reason') if len(marked) == 1 else ('are', "they don't", 'Reasons')
        )
        # A label quotes the code it is about, which can have several lines.
        lines = [f'\n  - {" ".join(m.label.split())}: {marks[m.id]}' for m in marked]
        notes.append(
            f'{len(marked)} more {are} marked as behaving like the reference, so {they} count. '
            f'{reasons} from `{EQUIVALENT_FILE}`:' + ''.join(lines)
        )
    return notes
