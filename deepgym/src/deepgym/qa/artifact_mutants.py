"""Wrong versions of a data file: the mutants of a JSON, CSV or text answer.

A reference that writes a report has no code to mutate. Each mutant here changes one
thing in the file and keeps every other byte, so a verifier that reads the text itself
still sees the layout the reference has:

* swap: two values trade places, between two keys of a JSON object or between two rows in
  one field. Counts, totals and the set of values stay as they were. Numbers that cannot
  swap, because they are equal or sit in a list whose order may not matter, pass one step
  from one to the other instead.
* perturb: one number goes up by one in its first digit, and by at least one. In JSON a
  true or false is flipped. A string in JSON or in a table cell has each letter and digit
  replaced by the next one.
* drop: one key, list item, row or line is removed, and in JSON a string is emptied. A null,
  0, false or empty value stays, since a verifier may read a missing key as that value, and
  so do a row of empty cells and zeros and a line whose numbers are all 0. So does a line of
  text in which QA changes no number: it may be a title that no verifier reads.

A file in which QA can only drop or empty values has no mutants: none of those would put a
wrong value in front of the verifier. Nor has a file QA does not know as data, since it may
be a program. :mod:`deepgym.qa.artifact_checks` and :mod:`deepgym.qa.mutants` grade the
mutants: each must miss full marks.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import replace
from functools import partial
from pathlib import PurePosixPath

from deepgym.json_reading import _unique_keys, read_json
from deepgym.qa.artifact_edits import (
    ROW,
    WRONG_VALUES,
    Change,
    Member,
    applied,
    dropped,
    moved,
    replaced,
    respelled,
    row_trades,
    text_lines,
    trades,
)
from deepgym.qa.artifact_sample import WrongVersions, sample
from deepgym.qa.artifact_tables import DELIMITERS, table_changes
from deepgym.qa.mutants import MAX_MUTANTS, Mutant, mutant_id

# Any other file may be a program, and a wrong version of a program is no wrong answer.
_TEXT_SUFFIXES = {'.json', '.jsonl', '.md', '.txt', *DELIMITERS}
_LIST_MARKER = re.compile(r'[ \t]*\d+[.)][ \t]')
# ponytail: left alone are a number with thousands separators or an exponent, one that
# touches a letter (12kg, v2) and one inside a date, a time, a range, a fraction, a path
# or a dotted version or address. Parse the format the file has to cover those.
_NUMBER = re.compile(
    r"""
    (?<![\w./-])        # not the end of a word, a version, a path, a range or a date
    (?<!\d:)            # nor of a time
    -?\d+(?:,\d{3})*    # digits, with any thousands groups, so such a number is read whole
    (?:\.\d+)?          # and a fraction
    (?![\w/:-]|\.\d)    # not the start of a word, a date, a time, a range or a version
    """,
    re.VERBOSE,
)
_decode = json.JSONDecoder().raw_decode


def _skip(text: str, at: int) -> int:
    """The offset of the first character from *at* on that is not JSON white space."""
    while text[at] in ' \t\r\n':
        at += 1
    return at


def _members(text: str, whole: Member) -> list[Member]:
    """The members of the JSON object or array that is the value of *whole* in valid *text*."""
    found: list[Member] = []
    keyed = text[whole.at] == '{'
    at = _skip(text, whole.at + 1)
    while text[at] not in '}]':
        first = at
        key: str | int = len(found)
        label = f'{whole.label}[{key}]'
        if keyed:
            key, at = _decode(text, at)
            at = _skip(text, _skip(text, at) + 1)  # past the colon
            label = f'{whole.label}.{key}' if whole.label else str(key)
        value, end = _decode(text, at)
        found.append(Member(label, key, first, at, end, value, (*whole.field, key)))
        at = _skip(text, end)
        if text[at] == ',':
            at = _skip(text, at + 1)
    # A list's values are one column, unless it is a row itself: then each has its own.
    if _are_one_table(found, keyed) or not (keyed or whole.field[-1:] == (ROW,)):
        return [replace(member, field=(*whole.field, ROW)) for member in found]
    return found


def _are_one_table(members: Sequence[Member], keyed: bool) -> bool:
    """Whether *members* are rows whose values mean the same under the same key. The rows of an
    object may be tables of their own, as in ``{"orders": [...], "late": [...]}``. They are rows of
    one if each has most of the keys that any of them has."""
    if not (keyed and _are_rows(members)):
        return _are_rows(members)
    rows = [set(row.value) for row in members if isinstance(row.value, dict)]
    every = set().union(*rows)
    return bool(rows) and all(len(row) * 2 > len(every) for row in rows)


def _are_rows(members: Sequence[Member]) -> bool:
    """Whether *members* are all objects, or all arrays: the rows of a table."""
    return len(members) > 1 and {member.kind for member in members} in ({'dict'}, {'list'})


def _json_changes(text: str) -> Iterator[Change]:
    """Every single change to the JSON object or array in *text*, nested ones included. The rows of
    a table trade one field at a time."""
    todo = [Member('', '', 0, _skip(text, 0), len(text), None)]
    while todo:
        whole = todo.pop()
        members = _members(text, whole)
        todo += [member for member in members if member.kind in ('dict', 'list')]
        keyed = text[whole.at] == '{'
        yield from trades(text, members, keyed=keyed)
        if _are_rows(members):
            rows = [_members(text, member) for member in members]
            yield from row_trades(text, rows, keyed=keyed)
        for index, member in enumerate(members):
            yield from moved(text, member)
            if member.kind == 'bool':
                old, new = ('true', 'false') if member.value else ('false', 'true')
                yield replaced(member, new, f'{member.label}: {old} -> {new}', 'flip')
            elif member.kind == 'str' and member.value:
                yield replaced(member, '""', f'empty {member.label}', 'empty')
                # Escapes stay escapes: half a pair of surrogates can be written no other way.
                spelled_in_ascii = text[member.at : member.end].isascii()
                write = partial(json.dumps, ensure_ascii=spelled_in_ascii)
                yield from respelled(member, member.value, write)
            if member.value:
                yield dropped(members, index)


def _text_changes(text: str) -> Iterator[Change]:
    """Every number in *text* put a step higher, and every line that holds one dropped.

    A number that only counts its line, as in "1. Paris", is no data and stays as it is.
    A line whose numbers are all 0 stays too, as a JSON key that holds 0 does.
    """
    lines = text_lines(text, 'line')
    for index, line in enumerate(lines):
        counted = _LIST_MARKER.match(text, line.start, line.end)
        raised: list[Change] = []
        valued = False
        numbers = [*_NUMBER.finditer(text, counted.end() if counted else line.start, line.end)]
        for place, found in enumerate(numbers):
            label = f'{line.label} column {found.start() - line.start + 1}'
            start, end = found.span()
            # Lines with as many numbers may be the rows of one table, and this is its column.
            field = (*line.field, len(numbers), place)
            raised += moved(text, replace(line, label=label, at=start, end=end, field=field))
            valued = valued or any(digit in found[0] for digit in '123456789')
        yield from raised
        if raised and valued:
            yield dropped(lines, index)


def _wrong_versions(
    text: str, changes: Iterable[Change], reads_the_same: Callable[[str], bool] | None = None
) -> WrongVersions:
    """The wrong versions that *changes* make of *text*, each alone, or a sample of them.

    A change that leaves the text as it was, or as an earlier change left it, makes none, nor does
    one after which it *reads_the_same*. If all that is left only drops or empties a value, there
    are none at all.
    """
    ordered = sorted(changes, key=lambda change: change.edits[0].start)
    if all(change.blank for change in ordered):
        return WrongVersions([], 0)
    # The hash and not the text: a large file has thousands of versions, each as long as it.
    seen = {hash(text)}
    found = []
    for change in ordered:
        source = applied(text, change)
        if hash(source) not in seen and not (reads_the_same and reads_the_same(source)):
            found.append(change)
        seen.add(hash(source))
    tried = sample(text, found, MAX_MUTANTS)
    fields = {change.field for change in found if change.kind in WRONG_VALUES}
    left_out = fields - {change.field for change in tried}
    mutants = [_mutant(text, change) for change in tried]
    return WrongVersions(mutants, len(found), len(fields), len(left_out))


def _mutant(text: str, change: Change) -> Mutant:
    source = applied(text, change)
    line = text.count('\n', 0, change.edits[0].start) + 1
    return Mutant(line=line, description=change.what, source=source, id=mutant_id(text, source))


def json_mutants(text: str) -> WrongVersions | None:
    """The wrong versions of the JSON object or array *text*, or None if it is not one.

    One that reads as the same JSON as *text* is left out. Dropping one of two equal keys would
    give one.

    Example:
        >>> [m.source for m in json_mutants('{"A": 7, "B": 11}').mutants][:2]
        ['{"B": 11}', '{"A": 11, "B": 7}']
    """
    try:
        document = read_json(text)
    except ValueError:
        return None
    if not isinstance(document, (dict, list)):
        return None
    try:
        read_json(text, object_pairs_hook=_unique_keys)
    except ValueError:  # Without a repeated key, no version reads the same, and none is parsed.
        return _wrong_versions(text, _json_changes(text), lambda it: json.loads(it) == document)
    return _wrong_versions(text, _json_changes(text))


def artifact_mutants(text: str, path: str = '') -> WrongVersions:
    """The wrong versions of the data file *text* that QA tries, in file order: all that it can
    make, or a sample of :data:`~deepgym.qa.mutants.MAX_MUTANTS` if there are more.

    A JSON object or array is read as one whatever *path* is. Otherwise the name decides: a
    .csv or .tsv file is a table, if QA can change a value in its cells, and that or a
    .json, .jsonl, .md or .txt file is lines of text. A file of any other type has none.

    Example:
        >>> [m.description for m in artifact_mutants('total: 42\\n', 'answer.txt').mutants]
        ['drop line 1', 'line 1 column 8: 42 -> 52']
    """
    found = json_mutants(text)
    if found is not None:
        return found
    suffix = PurePosixPath(path).suffix.lower()
    delimiter = DELIMITERS.get(suffix)
    table = table_changes(text, delimiter) if delimiter else None
    if table is not None and not all(change.blank for change in table):
        return _wrong_versions(text, table)
    return _wrong_versions(text, _text_changes(text) if suffix in _TEXT_SUFFIXES else ())
