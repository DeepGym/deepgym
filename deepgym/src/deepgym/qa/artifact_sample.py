"""A sample of the wrong versions of a data file, where QA can make more than it tries.

A table of 300 rows and 4 columns has 2,400, and each is a run of its own. An even step through
them would be a poor sample: every row has the same eight changes, so a step of 24 would try one of
them alone, and always in the same column.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from deepgym.qa.artifact_edits import WRONG_VALUES, Change, Field, Kind
from deepgym.qa.mutants import Mutant

_Group = tuple[Field, Kind]
"""The changes of one kind in one field."""

_FEW = 12
"""As many values as a field with only a few may have, such as yes and no, or the months. A verifier
may pass over the rows with one of them, and they may be rare."""

_OF_EACH_KIND = 5
"""How many changes of each kind a sample has at least. A file can have more fields than the sample
has places, and they would take them all."""

_VALUES = 3
"""How many wrong values a sample has for each trade, and for each row dropped, if a file has enough
of them. A few of those show that a verifier compares only a set of values or a total, or lets a row
be missing. Only a wrong value shows that it passes over a field in some of the rows."""

_GOLDEN = (5**0.5 - 1) / 2
"""The golden ratio. What its multiples have after the point leaves no wide gap between 0 and 1,
however many of them are taken, and fits no pattern in a file. Even steps do: a step of 24 rows
meets one month alone in a table that lists the twelve of each store."""


@dataclass(frozen=True)
class WrongVersions:
    """The wrong versions of a data file that QA grades."""

    mutants: list[Mutant]
    of: int
    """How many it can make."""
    fields: int = 0
    """In how many fields it can put a wrong value, such as columns or keys."""
    fields_left_out: int = 0
    """In how many of those the *mutants* put none."""

    def sampled(self, name: str) -> str:
        """What a report says of a sample of the file *name*, or '' if every version is graded."""
        if len(self.mutants) == self.of:
            return ''
        said = (
            f'a sample: {len(self.mutants)} of the {self.of:,} wrong versions of {name}, with a '
            'share for each field and each kind of change, spread over the whole file'
        )
        if self.fields_left_out:
            left_out = f'{self.fields_left_out:,} of its {self.fields:,} fields'
            said += f'; {left_out} get no wrong value of their own'
        return said


def sample(text: str, changes: Sequence[Change], most: int) -> list[Change]:
    """At most *most* of the *changes* of *text*, which are in the order of the file, and so are
    these.

    Each field and each kind of change gets its share (see :func:`_shares`), spread over the whole
    file, and not in the same rows for each. The first and the last row are always in (see
    :func:`_ends`). The same file has the same sample.
    """
    if len(changes) <= most:
        return list(changes)
    groups = [(change.field, change.kind) for change in changes]
    picked = _ends(changes)
    left: defaultdict[_Group, list[int]] = defaultdict(list)
    for at, group in enumerate(groups):
        if at not in picked:
            left[group].append(at)
    first = {group: _first(text, changes, places) for group, places in left.items()}
    for turn, group in enumerate(_shares(groups, [groups[at] for at in picked], most)):
        places = first[group].pop() if first[group] else left[group]
        at = places[int(turn * _GOLDEN % 1 * len(places))]
        left[group].remove(at)
        picked.add(at)
    return [changes[at] for at in sorted(picked)]


def _ends(changes: Sequence[Change]) -> set[int]:
    """The places of a wrong value in the first row and of the last one in the file, as a verifier
    may miss one row at an end. The first row ends where a field comes again. Its last value is
    taken: the first one may be a key, and a row with a wrong key is an unknown one, not a row that
    is missed."""
    wrong_values = [at for at, change in enumerate(changes) if change.kind in WRONG_VALUES]
    row: dict[Field, int] = {}
    for at in wrong_values:
        if row.setdefault(changes[at].field, at) != at:
            break
    return {*list(row.values())[-1:], *wrong_values[-1:]}


def _first(text: str, changes: Sequence[Change], places: Sequence[int]) -> list[list[int]]:
    """Of the *places* of one group, those from which a sample takes one each before any other, the
    last of them first: what a verifier may overlook that reads the rest.

    * The drop of a list's last row: a verifier that compares no more rows than an answer has pays
      for this one, and for no other that is missing.
    * A wrong value in the place of each one, the rarest first, if the field has only a few.
    """
    kind = changes[places[0]].kind
    if kind == 'drop':
        return [[places[-1]]]
    values: defaultdict[str, list[int]] = defaultdict(list)
    for at in places:
        edit = changes[at].edits[0]
        values[text[edit.start : edit.end]].append(at)
    few = kind in WRONG_VALUES and len(values) <= _FEW
    return sorted(values.values(), key=len, reverse=True) if few else []


def _shares(groups: Sequence[_Group], given: Sequence[_Group], most: int) -> Iterator[_Group]:
    """Whose each of *most* places in a sample is, without those *given* already: the places of one
    group after those of another. *groups* names each group once for each change that it has.

    A place goes to the group that has the fewest, where three wrong values count as one (see
    :data:`_VALUES`). Of the groups that are due, one goes first whose field has the fewest, then
    one of the rarest kind, and then the largest. So with more groups than places, every field gets
    one before another gets two.
    """
    sizes = Counter(groups)
    # In file order, the first fields alone would get the places if there are more fields.
    spread = [group for _, group in sorted(enumerate(sizes), key=lambda it: it[0] * _GOLDEN % 1)]
    order = sorted(spread, key=lambda group: -sizes[group])
    has = Counter[object]()  # how many places each group, each field and each kind has

    def due(group: _Group) -> tuple[bool, float, int, int]:
        field, kind = group
        weight = _VALUES if kind in WRONG_VALUES else 1
        return has[kind] >= _OF_EACH_KIND, has[group] / weight, has[field], has[kind]

    for group in given:
        has.update((group, *group))
    for _ in range(most - len(given)):
        group = min((group for group in order if has[group] < sizes[group]), key=due)
        has.update((group, *group))
    for group in order:
        yield from [group] * (has[group] - given.count(group))
