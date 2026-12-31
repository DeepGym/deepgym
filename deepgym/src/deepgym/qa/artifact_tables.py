"""Read a .csv or .tsv answer as a table, and list every single change to it.

:mod:`deepgym.qa.artifact_mutants` makes the mutants from the changes. A file that is no
table QA can make sense of is read there as lines of text.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from deepgym.qa.artifact_edits import (
    Change,
    Member,
    as_number,
    dropped,
    moved,
    respelled,
    row_trades,
    text_lines,
)

DELIMITERS = {'.csv': ',', '.tsv': '\t'}
"""The delimiter of each type of file that QA reads as a table."""

_Span = tuple[int, int]


def _blank(text: str, line: Member) -> bool:
    return not text[line.start : line.end].strip()


def _cell_spans(text: str, lines: Sequence[Member], delimiter: str) -> list[list[_Span]] | None:
    """Where the cells of each line of a delimited table start and end, or None.

    A cell is plain, or in double quotes with any quote inside it doubled, as the csv
    module writes one. None for a table written another way, or with a line break in a cell.
    """
    cell = re.compile(rf'("(?:[^"]|"")*"|[^"{delimiter}]*)({delimiter}|$)')
    table = []
    for line in lines:
        spans = []
        at = line.start
        while True:
            found = cell.match(text, at, line.end)
            if found is None:
                return None
            spans.append(found.span(1))
            if not found[2]:
                break
            at = found.end()
        table.append(spans)
    return table


def _cell(text: str, line: Member, title: str, column: int, start: int, end: int) -> Member:
    """One cell of a table.

    A number, in quotes or not, is the number alone, so it can trade with any other. Any
    other cell is text. It moves with its quotes and its padding and is compared without
    them: a reader that strips its cells takes it for the same value either way.
    """
    label, field = f'{line.label} {title}', (*line.field, column)
    quoted = text.startswith('"', start, end)
    at, stop = (start + 1, end - 1) if quoted else (start, end)
    number = as_number(text[at:stop])
    if number is None:
        return Member(label, column, start, start, end, text[at:stop].strip(), field)
    return Member(label, column, start, at, stop, number, field)


def _row(text: str, line: Member, spans: Sequence[_Span], titles: Sequence[str]) -> list[Member]:
    """The cells of one row, each named by its column's title, or by its number."""
    cells = []
    for column, (start, end) in enumerate(spans):
        title = titles[column] if column < len(titles) else ''
        cells.append(_cell(text, line, title or f'column {column + 1}', column, start, end))
    return cells


def _titles(text: str, line: Member, spans: Sequence[_Span]) -> list[str]:
    """The column titles in a table's first row, or none if a number says it is data."""
    cells = _row(text, line, spans, titles=())
    if any(cell.kind == 'number' for cell in cells):
        return []
    titles = [str(cell.value) for cell in cells]
    # Two columns with one title go by their numbers instead.
    return [title if titles.count(title) == 1 else '' for title in titles]


def table_changes(text: str, delimiter: str) -> list[Change] | None:
    """Every single change to a delimited table, or None if QA cannot tell its cells apart.

    A cell trades with the one below it, a number goes up, any other cell is respelled and
    a row with a cell that is neither empty nor 0 is dropped. A first row with no number in
    it is taken for a header: it stays as it is and names the cells below it. A file with
    one cell of text on each row is no table QA can tell from lines of text.
    """
    lines = text_lines(text, 'row')
    table = _cell_spans(text, lines, delimiter)
    if table is None:
        return None
    filled = [index for index, line in enumerate(lines) if not _blank(text, line)]
    titles = _titles(text, lines[filled[0]], table[filled[0]]) if len(filled) > 1 else []
    if titles:
        filled = filled[1:]
    rows = [_row(text, lines[index], table[index], titles) for index in filled]
    # Such a file may use another delimiter, and then a row holds several values.
    if all(len(row) == 1 and row[0].kind == 'str' for row in rows):
        return None
    changes = list(row_trades(text, rows, keyed=False))
    for index, row in zip(filled, rows, strict=True):
        for cell in row:
            changes += moved(text, cell)
            if cell.kind == 'str':
                changes += respelled(cell, text[cell.at : cell.end])
        # A row of empty cells and zeros stays, as a JSON key that holds 0 or "" does.
        if any(cell.value for cell in row):
            changes.append(dropped(lines, index))
    return changes
