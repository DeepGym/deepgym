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
from collections.abc import Iterable, Iterator
from dataclasses import replace
from functools import partial
from pathlib import PurePosixPath

from deepgym.json_reading import read_json
from deepgym.qa.artifact_edits import (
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
from deepgym.qa.artifact_tables import DELIMITERS, table_changes
from deepgym.qa.mutants import Mutant, mutant_id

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


def _members(text: str, start: int, prefix: str) -> list[Member]:
    """The members of the JSON object or array that starts at *start* in valid *text*."""
    found: list[Member] = []
    keyed = text[start] == '{'
    at = _skip(text, start + 1)
    while text[at] not in '}]':
        first = at
        key: str | int = len(found)
        label = f'{prefix}[{key}]'
        if keyed:
            key, at = _decode(text, at)
            at = _skip(text, _skip(text, at) + 1)  # past the colon
            label = f'{prefix}.{key}' if prefix else str(key)
        value, end = _decode(text, at)
        found.append(Member(label, key, first, at, end, value))
        at = _skip(text, end)
        if text[at] == ',':
            at = _skip(text, at + 1)
    return found


def _json_changes(text: str) -> Iterator[Change]:
    """Every single change to the JSON object or array in *text*, nested ones included.

    Members that are all objects, or all arrays, are the rows of a table: they trade one
    field at a time.
    """
    todo = [(_skip(text, 0), '')]
    while todo:
        start, prefix = todo.pop()
        members = _members(text, start, prefix)
        todo += [(member.at, member.label) for member in members if member.kind in ('dict', 'list')]
        keyed = text[start] == '{'
        yield from trades(text, members, keyed=keyed)
        if len(members) > 1 and {member.kind for member in members} in ({'dict'}, {'list'}):
            rows = [_members(text, member.at, member.label) for member in members]
            yield from row_trades(text, rows, keyed=keyed)
        for index, member in enumerate(members):
            yield from moved(text, member)
            if member.kind == 'bool':
                old, new = ('true', 'false') if member.value else ('false', 'true')
                yield replaced(member, new, f'{member.label}: {old} -> {new}')
            elif member.kind == 'str' and member.value:
                yield replaced(member, '""', f'empty {member.label}', blank=True)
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
        for found in _NUMBER.finditer(text, counted.end() if counted else line.start, line.end):
            label = f'{line.label} column {found.start() - line.start + 1}'
            raised += moved(text, replace(line, label=label, at=found.start(), end=found.end()))
            valued = valued or any(digit in found[0] for digit in '123456789')
        yield from raised
        if raised and valued:
            yield dropped(lines, index)


def _mutants(text: str, changes: Iterable[Change]) -> Iterator[Mutant]:
    """Apply each of *changes* to *text* alone, in the order they sit in the file.

    A change that leaves the text as it was, or as an earlier change left it, is no mutant.
    Nor is any of them, if they all only drop or empty a value.
    """
    ordered = sorted(changes, key=lambda change: change.edits[0].start)
    if all(change.blank for change in ordered):
        return
    # The hash and not the text: a large file has thousands of mutants, each as long as it.
    seen = {hash(text)}
    for change in ordered:
        source = applied(text, change)
        if hash(source) not in seen:
            seen.add(hash(source))
            line = text.count('\n', 0, change.edits[0].start) + 1
            yield Mutant(
                line=line, description=change.what, source=source, id=mutant_id(text, source)
            )


def json_mutants(text: str) -> Iterator[Mutant] | None:
    """Every wrong version of the JSON object or array *text*, or None if it is not one.

    A mutant that reads as the same JSON as *text* is left out. Dropping one of two equal
    keys would give one.

    Example:
        >>> [m.source for m in json_mutants('{"A": 7, "B": 11}')][:2]
        ['{"B": 11}', '{"A": 11, "B": 7}']
    """
    try:
        document = read_json(text)
    except ValueError:
        return None
    if not isinstance(document, (dict, list)):
        return None
    found = _mutants(text, _json_changes(text))
    # ponytail: parsing a mutant takes far longer than making it (3.5 ms for a 120 KB
    # file), though far less than replaying it. Only a repeated key needs the parse: look
    # for one first if listing mutants is ever what takes the time.
    return (mutant for mutant in found if json.loads(mutant.source) != document)


def artifact_mutants(text: str, path: str = '') -> Iterator[Mutant]:
    """Every wrong version of the data file *text* that QA can make, in file order.

    A JSON object or array is read as one whatever *path* is. Otherwise the name decides: a
    .csv or .tsv file is a table, if QA can change a value in its cells, and that or a
    .json, .jsonl, .md or .txt file is lines of text. A file of any other type has none.

    Example:
        >>> [m.description for m in artifact_mutants('total: 42\\n', 'answer.txt')]
        ['drop line 1', 'line 1 column 8: 42 -> 52']
    """
    found = json_mutants(text)
    if found is not None:
        return found
    suffix = PurePosixPath(path).suffix.lower()
    delimiter = DELIMITERS.get(suffix)
    table = table_changes(text, delimiter) if delimiter else None
    if table is not None and not all(change.blank for change in table):
        return _mutants(text, table)
    return _mutants(text, _text_changes(text) if suffix in _TEXT_SUFFIXES else ())
