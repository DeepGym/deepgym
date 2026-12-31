"""The sample of a large data file's wrong versions: it finds what all of them find in a verifier
that leaves something out, unless that is a handful of rows."""

from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter
from collections.abc import Callable, Sequence
from itertools import pairwise

import pytest

from deepgym.qa.artifact_mutants import artifact_mutants
from deepgym.qa.artifact_sample import WrongVersions

Row = list[str]
_HEAD = ['order', 'fee', 'state', 'month']
_MONTHS = 'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split()


def _table(rows: Sequence[Row], head: Row) -> str:
    return '\n'.join(','.join(row) for row in [head, *rows]) + '\n'


def _orders(many: int) -> list[Row]:
    """An order each, with a fee that is often 0 and a state that is rarely another than ok. The
    months come round every twelve rows."""
    draw = random.Random(4)
    return [
        [
            f'A{1000 + n}',
            draw.choice(['0.00', f'{draw.randint(100, 9999) / 100:.2f}']),
            'late' if n in (57, 211) else 'ok',
            _MONTHS[n % 12],
        ]
        for n in range(many)
    ]


_ROWS = _orders(300)
_FILE = _table(_ROWS, _HEAD)


def _sample(text: str, path: str) -> WrongVersions:
    tried = artifact_mutants(text, path)
    assert len({mutant.source for mutant in tried.mutants} - {text}) == len(tried.mutants) == 100
    return tried


def _all(text: str, path: str, monkeypatch: pytest.MonkeyPatch) -> WrongVersions:
    with monkeypatch.context() as patch:
        patch.setattr('deepgym.qa.artifact_mutants.MAX_MUTANTS', 10**6)
        return artifact_mutants(text, path)


def _column(rows: Sequence[Row], at: int) -> list[str]:
    return [row[at] for row in rows]


def _but(rows: Sequence[Row], at: int) -> list[Row]:
    return [row[:at] + row[at + 1 :] for row in rows]


def _near(left: Row, right: Row) -> bool:
    fees = float(left[1]), float(right[1])
    return _but([left], 1) == _but([right], 1) and abs(fees[0] - fees[1]) <= 0.05 * fees[1]


_WEAK: dict[str, Callable[[list[Row]], bool]] = {
    **{
        f'{name} is not read': lambda got, at=at: _but(got, at) == _but(_ROWS, at)
        for at, name in enumerate(_HEAD)
    },
    **{
        f'the values of {name} count in any order': lambda got, at=at: (
            _but(got, at) == _but(_ROWS, at)
            and sorted(_column(got, at)) == sorted(_column(_ROWS, at))
        )
        for at, name in enumerate(_HEAD)
    },
    'only the total of the fees counts': lambda got: (
        _but(got, 1) == _but(_ROWS, 1)
        and round(sum(map(float, _column(got, 1))), 2)
        == round(sum(map(float, _column(_ROWS, 1))), 2)
    ),
    'a fee may be 5 % off': lambda got: len(got) == 300 and all(map(_near, got, _ROWS)),
    'a row may be missing': lambda got: all(row in _ROWS for row in got),
    'no more rows are compared than the answer has': lambda got: got == _ROWS[: len(got)],
    'only the first 100 rows are read': lambda got: got[:100] == _ROWS[:100],
    'only the last 270 rows are read': lambda got: got[-270:] == _ROWS[-270:],
    'the first row is not read': lambda got: got[1:] == _ROWS[1:],
    'the last row is not read': lambda got: got[:299] == _ROWS[:299],
    'the first order is passed over': lambda got: (
        _column(got, 0) == _column(_ROWS, 0) and got[1:] == _ROWS[1:]
    ),
    'orders that are late are passed over': lambda got: (
        len(got) == 300 and all(row in got for row in _ROWS if row[2] != 'late')
    ),
    **{
        f'the rows of {month} are not read': lambda got, at=at: (
            len(got) == 300 and all(got[n] == _ROWS[n] for n in range(300) if n % 12 != at)
        )
        for at, month in enumerate(_MONTHS)
    },
}
"""What a weak verifier says of a table's rows, whose right version is :data:`_ROWS`."""


def _rows(versions: WrongVersions) -> list[list[Row]]:
    """The rows of each of the wrong *versions* of a table."""
    return [list(csv.reader(mutant.source.splitlines()))[1:] for mutant in versions.mutants]


def _paid_by(passes: Callable[[list[Row]], bool], versions: WrongVersions) -> int:
    """For how many of the wrong *versions* a verifier gives full marks."""
    return sum(map(passes, _rows(versions)))


@pytest.mark.parametrize('passes', _WEAK.values(), ids=_WEAK)
def test_a_verifier_that_leaves_something_out_is_found(
    passes: Callable[[list[Row]], bool], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert passes(_ROWS)
    assert _paid_by(passes, _all(_FILE, 'orders.csv', monkeypatch))
    assert _paid_by(passes, _sample(_FILE, 'orders.csv'))


def test_each_column_and_kind_has_its_share_and_a_wrong_value_more_than_a_trade() -> None:
    changed = Counter(
        re.sub(r'\d+(\.\d+)?', 'N', mutant.description.partition(':')[0].partition(' and ')[0])
        for mutant in _sample(_FILE, 'orders.csv').mutants
    )

    others = {what for what in changed if what.startswith(('swap', 'redistribute', 'drop'))}
    assert len(changed) == 10 and len(others) == 6
    assert all(4 <= changed[what] <= 10 for what in others)
    assert all(12 <= changed[what] <= 18 for what in changed.keys() - others)


def test_each_of_a_few_values_has_its_turn_also_a_rare_one() -> None:
    replaced = set()
    for rows in _rows(_sample(_FILE, 'orders.csv')):
        wrong = [
            (_HEAD[at], old)
            for row, right in zip(rows, _ROWS)
            for at, (new, old) in enumerate(zip(row, right))
            if new != old
        ]
        replaced |= set(wrong) if len(wrong) == 1 else set()

    assert replaced >= {('state', 'ok'), ('state', 'late'), *(('month', m) for m in _MONTHS)}


def test_the_sample_is_spread_over_the_rows_and_always_the_same() -> None:
    tried = _sample(_FILE, 'orders.csv').mutants

    lines = sorted({mutant.line for mutant in tried})
    assert lines[0] == 2 and lines[-1] == 301
    assert max(after - before for before, after in pairwise(lines)) <= 15
    assert tried == _sample(_FILE, 'orders.csv').mutants
    assert [mutant.line for mutant in tried] == sorted(mutant.line for mutant in tried)


def test_a_file_with_no_more_than_a_hundred_gets_them_all() -> None:
    few = {
        'orders.csv': _table(_ROWS[:5], _HEAD),
        'counts.csv': _table([[str(n)] for n in range(1, 21)], ['count']),
        'report.md': '# Orders\n\nPaid: 12.50 for 3 orders.\n\nLate: 4\n',
    }
    for path, text in few.items():
        found = artifact_mutants(text, path)
        assert 0 < len(found.mutants) == found.of <= 100
        assert found.sampled(path) == ''


@pytest.mark.parametrize(
    ('columns', 'left_out'),
    [(60, ''), (120, '; 26 of its 120 fields get no wrong value of their own')],
)
def test_a_wide_table_has_a_change_in_as_many_columns_as_it_can(
    columns: int, left_out: str
) -> None:
    draw = random.Random(5)
    rows = [[str(draw.randint(1, 900)) for _ in range(columns)] for _ in range(40)]
    head = [f'c{n}' for n in range(columns)]

    tried = _sample(_table(rows, head), 'wide.csv')

    named = {name for mutant in tried.mutants for name in re.findall(r'c\d+', mutant.description)}
    # Five rows are dropped, and the last column has a change in the first and the last row.
    assert len(named) == min(columns, 94)
    assert tried.sampled('wide.csv').endswith('spread over the whole file' + left_out)


def test_a_json_file_has_a_field_for_each_key_and_one_for_that_key_of_all_rows() -> None:
    draw = random.Random(6)
    shops = [
        {
            'id': f'S{n}',
            'open': draw.random() < 0.9,
            'totals': {'net': draw.randint(100, 9999), 'tax': draw.randint(1, 99)},
            'days': [draw.randint(1, 99) for _ in range(7)],
        }
        for n in range(40)
    ]
    text = json.dumps({'period': 'Q3', 'shops': shops, 'sum': {'net': 4711, 'count': 40}})

    tried = _sample(text, 'report.json')

    changed = {re.sub(r'\[\d+\]', '[]', m.description.partition(': ')[0]) for m in tried.mutants}
    fields = ['id', 'open', 'totals.net', 'totals.tax', *['days[]']]
    assert changed >= {'period', 'sum.net', 'sum.count', *(f'shops[].{name}' for name in fields)}
    assert tried.fields_left_out == 0


def test_the_last_item_of_each_kind_of_list_is_dropped() -> None:
    """A verifier may compare no more items than an answer has, in one of the lists alone."""
    orders = [{'no': n, 'items': [n, n + 1, n + 2]} for n in range(100, 200)]
    text = json.dumps({'orders': orders, 'late': [101, 105], 'shops': ['North', 'South']})

    dropped = {m.description for m in _sample(text, 'report.json').mutants if m.line == 1}

    assert dropped >= {'drop orders[99]', 'drop orders[99].items[2]', 'drop late[1]'}
    assert 'drop shops[1]' in dropped


_NUMBERS = range(100, 200)


@pytest.mark.parametrize(
    ('document', 'fields'),
    [
        ({'amounts': list(range(100, 400))}, 1),
        ([[f'A{n}', n, n * 3] for n in _NUMBERS], 3),
        # Rows under keys of their own, some with a note.
        (
            {
                f'A{n}': {'net': n, 'tax': n * 3, **({'note': 'x'} if n % 9 else {})}
                for n in _NUMBERS
            },
            3,
        ),
        # Two tables that have a key in common.
        ({name: [{'id': f'{name}{n}', 'net': n} for n in _NUMBERS] for name in ('in', 'out')}, 4),
    ],
    ids=['a list', 'rows', 'rows under keys', 'two tables'],
)
def test_what_a_field_is_in_json(document: object, fields: int) -> None:
    tried = _sample(json.dumps(document), 'report.json')

    assert (tried.fields, tried.fields_left_out) == (fields, 0)


def test_a_line_of_its_own_shape_in_a_text_is_never_left_out() -> None:
    lines = [f'Shop {n} sold {n * 3} boxes for {n * 7}.50 EUR.' for n in range(100, 200)]
    text = '\n'.join(['# Sales', '', *lines[:50], 'Subtotal: 77', *lines[50:]]) + '\n'

    tried = _sample(text, 'report.md')

    assert 'line 53 column 11: 77 -> 87' in {mutant.description for mutant in tried.mutants}


def test_a_json_object_of_300_keys_says_how_many_of_them_stay() -> None:
    text = json.dumps({f'k{n}': n * 7 for n in range(1, 301)})

    tried = _sample(text, 'counts.json')

    raised = [m for m in tried.mutants if '->' in m.description]
    assert 70 <= len(raised) <= 90
    assert tried.sampled('counts.json') == (
        f'a sample: 100 of the {tried.of:,} wrong versions of counts.json, with a share for each '
        'field and each kind of change, spread over the whole file; '
        f'{300 - len(raised)} of its 300 fields get no wrong value of their own'
    )
