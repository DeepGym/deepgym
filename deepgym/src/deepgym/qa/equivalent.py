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

from deepgym.json_reading import read_json
from deepgym.models import Environment

if TYPE_CHECKING:
    from deepgym.qa.mutants import Mutant

EQUIVALENT_FILE = 'equivalent_mutants.json'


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
    marks = read_json(path.read_text(encoding='utf-8'))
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
) -> list[str]:
    """What the report says of *marks*: the mutants of *found* they excuse (*marked*, which
    survived) and the stale ones, for a mutant the verifier *killed* or for no mutant."""
    notes = []
    if marked:
        excused = '; '.join(f'{mutant.label}: {marks[mutant.id]}' for mutant in marked)
        notes.append(f'{len(marked)} equivalent (marked): {excused}')
    missing = sorted(marks.keys() - {mutant.id for mutant in found})
    stale = [f'{mutant.label} (killed)' for mutant in killed]
    stale += [f'{key} (not among these mutants)' for key in missing]
    if stale:
        notes.append('stale marks: ' + '; '.join(stale))
    return notes
