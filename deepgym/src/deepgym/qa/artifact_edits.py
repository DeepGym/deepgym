"""The single edits that make one value of an answer wrong.

An answer is read into members: the values of a JSON object or array, the rows and cells
of a table, the lines of a text, or the values of a literal in Python code, each with its
place in the text. The edits here work on members alone, so every format shares them.
:mod:`deepgym.qa.artifact_mutants` reads JSON and text, :mod:`deepgym.qa.artifact_tables`
tables and :mod:`deepgym.qa.mutants` the literals.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from decimal import MAX_PREC, Context, Decimal, InvalidOperation
from string import ascii_lowercase, ascii_uppercase, digits
from typing import Literal

Kind = Literal['up', 'flip', 'respell', 'empty', 'drop', 'swap', 'near swap', 'redistribute']
"""What a change does: a number goes up, a true or false is flipped, a string is respelled or
emptied, a member is dropped, or two trade. A near swap is one of two numbers that a verifier with a
small tolerance can take for each other."""
WRONG_VALUES: frozenset[Kind] = frozenset({'up', 'flip', 'respell'})
"""The kinds that put one wrong value in the place of a right one, and change nothing else."""
Field = tuple[str | int, ...]
"""What values of one meaning have in common, such as those of a column: the keys that lead to them,
with :data:`ROW` in place of each row's own."""
ROW = '*'

_LINE_BREAK = re.compile(r'\r\n|\r|\n')
_add = Context(prec=MAX_PREC).add
"""Decimal addition that rounds nothing, however many digits a number has."""


def _next(characters: str) -> str:
    return characters[1:] + characters[:1]


_RESPELL = str.maketrans(
    ascii_lowercase + ascii_uppercase + digits,
    _next(ascii_lowercase) + _next(ascii_uppercase) + _next(digits),
)


@dataclass(frozen=True)
class Edit:
    """Put *new* in place of the text from *start* up to *end*."""

    start: int
    end: int
    new: str


@dataclass(frozen=True)
class Change:
    """What one mutant changes, in words, and the edits that make it, in file order."""

    what: str
    edits: tuple[Edit, ...]
    kind: Kind
    field: Field = ()
    """That of the value which it makes wrong, or of two that trade. If it drops or empties a
    member, or two members of one object or list trade, it is the field of what holds them."""

    @property
    def blank(self) -> bool:
        """Whether it only removes or empties a value. That puts no wrong value in the file, so
        on its own it does not show that a verifier reads the values."""
        return self.kind in ('drop', 'empty')


@dataclass(frozen=True)
class Member:
    """One value of a JSON document or of a literal in code, one row or cell, or one line."""

    label: str
    key: str | int
    """Its key in an object, else its position."""
    start: int
    """Where the member starts: at its key in an object, else at its value."""
    at: int
    end: int
    """The text of the value is ``text[at:end]``."""
    value: object
    field: Field = ()

    @property
    def kind(self) -> str:
        """The value's type. Members of one kind can trade and the file keeps its shape."""
        if isinstance(self.value, bool):
            return 'bool'
        if isinstance(self.value, (int, float, Decimal)):
            return 'number'
        return type(self.value).__name__


def text_lines(text: str, name: str) -> list[Member]:
    """The lines of *text* as members, each named *name* and its number.

    Line breaks separate them, so a text that ends with one has an empty last line.
    """
    breaks = [found.span() for found in _LINE_BREAK.finditer(text)]
    starts = [0, *(end for _, end in breaks)]
    ends = [*(start for start, _ in breaks), len(text)]
    return [
        Member(f'{name} {number}', number, start, start, end, text[start:end], (ROW,))
        for number, (start, end) in enumerate(zip(starts, ends, strict=True), 1)
    ]


def applied(text: str, change: Change) -> str:
    """*text* with the edits of *change* made."""
    pieces = []
    last = 0
    for edit in change.edits:
        pieces += [text[last : edit.start], edit.new]
        last = edit.end
    return ''.join(pieces) + text[last:]


def as_number(text: str) -> Decimal | None:
    """The number *text* spells, padding aside, or None if it spells none a float can hold."""
    try:
        value = Decimal(text.strip())
    except InvalidOperation:
        return None
    if not value.is_finite():
        return None
    held = float(value)
    # A float holds it if it stays finite there, and is zero only when the number is.
    return value if math.isfinite(held) and bool(held) == bool(value) else None


def _step(number: Decimal) -> Decimal:
    """How far from *number* a wrong value is put: one in its first digit, and at least one.

    That is at least 1 and more than 9% of the larger of the two values, so a verifier that
    grades with a smaller tolerance still sees a wrong value. One more could pass for the
    right one.
    """
    return Decimal(f'1E{max(number.adjusted(), 0)}')


def _is_float(spelled: str) -> bool:
    """Whether a number is spelled with a fraction or an exponent."""
    return any(mark in spelled for mark in '.eE')


def _plus(text: str, number: Decimal, amount: Decimal) -> str:
    """*text*, which spells *number*, with *amount* added and its padding kept.

    A number spelled as a float stays one: 1e3 and one more is 1001.0. A verifier that
    prints a total would otherwise tell the wrong file by the type of its values alone.
    """
    old = text.strip()
    new = str(_add(number, amount))
    if _is_float(old) and not _is_float(new):
        new += '.0'
    return text.replace(old, new)


def _reads_the_same(old: str, new: str) -> bool:
    """Whether *new* reads as the float that *old* spells.

    A float holds about 16 digits, so a step that is small beside the number is lost: 1e18
    and one more is 1e18. A number spelled with digits alone is read whole.
    """
    return _is_float(old) and float(new) == float(old)


def replaced(member: Member, new: str, what: str, kind: Kind) -> Change:
    """The text of the member's value replaced by *new*."""
    field = member.field[:-1] if kind == 'empty' else member.field
    return Change(what, (Edit(member.at, member.end, new),), kind, field)


def moved(text: str, member: Member) -> Iterator[Change]:
    """The member's number, if its text is one, put one step higher."""
    old = text[member.at : member.end]
    number = as_number(old)
    if number is not None:
        new = _plus(old, number, _step(number))
        yield replaced(member, new, f'{member.label}: {old.strip()} -> {new.strip()}', 'up')


def respelled(member: Member, old: str, write: Callable[[str], str] = str) -> Iterator[Change]:
    """The string *old* that the member holds, respelled and put back the way *write* spells it.

    Each ASCII letter and digit becomes the next one, z becomes a and 9 becomes 0. The wrong
    value keeps the shape of the right one and none of its ASCII letters or digits, so a
    verifier that compares loosely (case, spacing, a near match) still sees another value.
    """
    # ponytail: a string with no ASCII letter or digit stays as it is. Shift code points
    # to cover other scripts.
    new = old.translate(_RESPELL)
    if new != old:
        what = f'{member.label}: each letter and digit replaced by the next'
        yield replaced(member, write(new), what, 'respell')


def dropped(members: Sequence[Member], index: int) -> Change:
    """The member at *index* removed, with the separator after it or, for the last, before it."""
    member = members[index]
    if index + 1 < len(members):
        start, end = member.start, members[index + 1].start
    else:
        start, end = (members[index - 1].end if index else member.start), member.end
    return Change(f'drop {member.label}', (Edit(start, end, ''),), 'drop', member.field[:-1])


def _are_near(left: Decimal | None, right: Decimal | None) -> bool:
    """Whether two numbers are nearer to each other than any wrong one that :func:`moved` gives."""
    if left is None or right is None:
        return False
    apart = abs(left - right)
    return apart < 1 or apart * 100 < 9 * max(abs(left), abs(right))


def trade(
    text: str, left: Member, right: Member, *, swap: bool, amounts: Sequence[Decimal] = ()
) -> Iterator[Change]:
    """Two members trade in ways that keep their total.

    Two that differ swap, when *swap* says their places tell them apart. Two numbers pass
    each of *amounts* from the right to the left. Given none, numbers that did not swap
    pass the smaller of their steps, or pass it the other way if that would only make
    them change places. An amount too small for either float to hold is not passed.
    """
    old_left, old_right = text[left.at : left.end], text[right.at : right.end]
    pair = f'{left.label} and {right.label}'
    field = left.field if left.field == right.field else left.field[:-1]

    def edits(new_left: str, new_right: str) -> tuple[Edit, Edit]:
        return Edit(left.at, left.end, new_left), Edit(right.at, right.end, new_right)

    # Two NaN differ in value and not in text: swapping them would change nothing.
    differ = old_left != old_right and (left.kind != right.kind or left.value != right.value)
    left_number, right_number = as_number(old_left), as_number(old_right)
    if swap and differ:
        kind = 'near swap' if _are_near(left_number, right_number) else 'swap'
        yield Change(f'swap {pair}', edits(old_right, old_left), kind, field)
    if left_number is None or right_number is None:
        return
    if not amounts and not (swap and differ):
        amount = min(_step(left_number), _step(right_number))
        amounts = (-amount if _add(left_number, amount) == right_number else amount,)
    for amount in amounts:
        new_left = _plus(old_left, left_number, amount)
        new_right = _plus(old_right, right_number, -amount)
        # Both have to change, or nothing passed from one to the other.
        if _reads_the_same(old_left, new_left) or _reads_the_same(old_right, new_right):
            continue
        what = f'redistribute {pair} ({amount:+f}, {-amount:+f})'
        yield Change(what, edits(new_left, new_right), 'redistribute', field)


def trades(text: str, members: Sequence[Member], *, keyed: bool) -> Iterator[Change]:
    """Each value trades with the next one of its kind.

    The keys of an object tell two values apart, so they can swap. In an array the order
    may not matter, so only numbers trade there, by passing a step along.
    """
    # ponytail: not with every other value. A verifier that checks every second key and the
    # total is missed; trading all pairs would catch it at a cost that grows with the square.
    latest: dict[str, Member] = {}
    for member in members:
        if member.kind in latest:
            yield from trade(text, latest[member.kind], member, swap=keyed)
        latest[member.kind] = member


def _others(row: Sequence[Member], key: str | int) -> dict[str | int, object]:
    return {cell.key: cell.value for cell in row if cell.key != key}


def row_trades(text: str, rows: Sequence[Sequence[Member]], *, keyed: bool) -> Iterator[Change]:
    """Each field trades between a row and the row after it, if both hold one kind of value.

    Two rows that differ in that field alone would only change places if it swapped, so
    there a number passes a step along instead. Rows that are *keyed* can always swap: a
    key outside the row tells them apart.
    """
    for above, below in zip(rows, rows[1:]):
        fields = {cell.key: cell for cell in below}
        for cell in above:
            other = fields.get(cell.key)
            if other is not None and other.kind == cell.kind:
                apart = keyed or _others(above, cell.key) != _others(below, cell.key)
                yield from trade(text, cell, other, swap=apart)
