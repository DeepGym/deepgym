"""Wrong versions of a .csv or .tsv table: which cells trade, and what QA reads as a table."""

import pytest

from tests.test_qa_artifact_mutants import _changes, _moved


def _swaps(text: str) -> list[str]:
    return [what for what in _changes(text, 'table.csv') if what.startswith('swap')]


def test_a_table_trades_cells_of_one_column_and_keeps_its_header() -> None:
    respelled = 'each letter and digit replaced by the next'
    assert _changes('account,total\r\nA,7\r\nB,11\r\n', 'out/totals.csv') == {
        'swap row 2 account and row 3 account': 'account,total\r\nB,7\r\nA,11\r\n',
        f'row 2 account: {respelled}': 'account,total\r\nB,7\r\nB,11\r\n',
        'swap row 2 total and row 3 total': 'account,total\r\nA,11\r\nB,7\r\n',
        'row 2 total: 7 -> 8': 'account,total\r\nA,8\r\nB,11\r\n',
        'drop row 2': 'account,total\r\nB,11\r\n',
        f'row 3 account: {respelled}': 'account,total\r\nA,7\r\nC,11\r\n',
        'row 3 total: 11 -> 21': 'account,total\r\nA,7\r\nB,21\r\n',
        'drop row 3': 'account,total\r\nA,7\r\n',
    }
    # No header, no final newline, a quoted cell, and two equal numbers in one column.
    assert _changes('"Lee, K",7, x\nAnn,7,y', 'totals.csv') == {
        'swap row 1 column 1 and row 2 column 1': 'Ann,7, x\n"Lee, K",7,y',
        f'row 1 column 1: {respelled}': '"Mff, L",7, x\nAnn,7,y',
        'redistribute row 1 column 2 and row 2 column 2 (+1, -1)': '"Lee, K",8, x\nAnn,6,y',
        'row 1 column 2: 7 -> 8': '"Lee, K",8, x\nAnn,7,y',
        'swap row 1 column 3 and row 2 column 3': '"Lee, K",7,y\nAnn,7, x',
        f'row 1 column 3: {respelled}': '"Lee, K",7, y\nAnn,7,y',
        'drop row 1': 'Ann,7,y',
        f'row 2 column 1: {respelled}': '"Lee, K",7, x\nBoo,7,y',
        'row 2 column 2: 7 -> 8': '"Lee, K",7, x\nAnn,8,y',
        f'row 2 column 3: {respelled}': '"Lee, K",7, x\nAnn,7,z',
        'drop row 2': '"Lee, K",7, x',
    }
    assert _changes('A\t 7\nB\t 9\n', 'totals.tsv')['row 1 column 2: 7 -> 8'] == 'A\t 8\nB\t 9\n'
    # A number in quotes is still a number: it goes up inside its quotes.
    quoted = _changes('"name","amount"\n"A","5"\n"B","5"\n', 'quoted.csv')
    assert quoted['row 2 amount: 5 -> 6'] == '"name","amount"\n"A","6"\n"B","5"\n'


def test_a_table_mutant_reads_as_another_table_and_has_a_name_of_its_own() -> None:
    # A cell reads the same with quotes as without, so swapping the two tags changes nothing.
    assert _swaps('name,tag,n\nA,"x",1\nB,x,2\n') == [
        'swap row 2 name and row 3 name',
        'swap row 2 n and row 3 n',
    ]
    # Two columns with one title are told apart by their numbers.
    assert _moved('x,x\n5,5\n6,7\n', 'twice.csv') == [
        'row 2 column 1: 5 -> 6',
        'row 2 column 2: 5 -> 6',
        'row 3 column 1: 6 -> 7',
        'row 3 column 2: 7 -> 8',
    ]
    # A first row that holds a number is data, so a title such as a year is changed too.
    years = _moved('region,2024,2025\nNorth,10,12\n', 'years.csv')
    assert years[:2] == ['row 1 column 2: 2024 -> 3024', 'row 1 column 3: 2025 -> 3025']


def test_cells_that_differ_in_padding_alone_do_not_trade() -> None:
    # A reader that strips its cells would see the table it saw before the two roles swapped.
    assert _swaps('name,  role,n\nalice, admin,1\nbob,   admin,2\n') == [
        'swap row 2 name and row 3 name',
        'swap row 2 n and row 3 n',
    ]
    # Nor are two rows apart that differ in one field and in padding. Their names would
    # change places, and that reader would see the same rows in another order.
    assert _swaps('name,  role\nalice, admin\nbob,   admin\n') == []


@pytest.mark.parametrize('path', ['totals.csv', 'totals.tsv'])
def test_a_row_of_empty_cells_and_zeros_is_never_dropped(path: str) -> None:
    # As for a JSON key that holds 0 or "": a verifier may read a missing row as one.
    table = 'name,errors\nann,3\n,\n"",0\n0,0.00\n'
    if path.endswith('.tsv'):
        table = table.replace(',', '\t')

    drops = [what for what in _changes(table, path) if what.startswith('drop')]

    assert drops == ['drop row 2']


def test_a_table_whose_cells_qa_cannot_tell_apart_is_read_as_lines() -> None:
    # A quote inside a plain cell: QA cannot tell where the cells end.
    assert _changes('name,amount\n3" pipe,5\n', 'a.csv') == {
        'line 2 column 1: 3 -> 4': 'name,amount\n4" pipe,5\n',
        'drop line 2': 'name,amount\n',
        'line 2 column 9: 5 -> 6': 'name,amount\n3" pipe,6\n',
    }
    # Another delimiter leaves one column of text, with no value to change in a cell.
    assert _moved('a;b\n1;2\n', 'a.csv') == ['line 2 column 1: 1 -> 2', 'line 2 column 3: 2 -> 3']
