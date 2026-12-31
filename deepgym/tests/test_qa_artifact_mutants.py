"""Wrong versions of a JSON or text file: what each one changes, and what it keeps.

Those of a table are in tests/test_qa_artifact_tables.py.
"""

import json

import pytest

from deepgym.qa.artifact_mutants import artifact_mutants, json_mutants
from tests.trace_samples import TOO_DEEP


def _changes(text: str, path: str = '') -> dict[str, str]:
    return {mutant.description: mutant.source for mutant in artifact_mutants(text, path).mutants}


def _moved(text: str, path: str = 'answer.txt') -> list[str]:
    """The numbers that go up in *text*."""
    return [what for what in _changes(text, path) if '->' in what]


def test_json_values_swap_move_and_drop_while_every_other_byte_stays() -> None:
    assert _changes('{\n  "A": 7,\n\t"B":11\n}\n', 'report.json') == {
        'drop A': '{\n  "B":11\n}\n',
        'swap A and B': '{\n  "A": 11,\n\t"B":7\n}\n',
        'A: 7 -> 8': '{\n  "A": 8,\n\t"B":11\n}\n',
        'drop B': '{\n  "A": 7\n}\n',
        'B: 11 -> 21': '{\n  "A": 7,\n\t"B":21\n}\n',
    }


def test_each_json_type_changes_in_its_own_way() -> None:
    text = '{"errors": 0, "warnings": 0.0, "ok": true, "who": "ann", "why": null}'
    changes = _changes(text)

    assert list(changes) == [
        'redistribute errors and warnings (+1, -1)',  # equal numbers have nothing to swap
        'errors: 0 -> 1',
        'warnings: 0.0 -> 1.0',
        'drop ok',
        'ok: true -> false',
        'drop who',
        'empty who',
        'who: each letter and digit replaced by the next',
    ]
    redistributed = json.loads(changes['redistribute errors and warnings (+1, -1)'])
    assert redistributed == {**json.loads(text), 'errors': 1, 'warnings': -1.0}
    assert all(json.loads(source) != json.loads(text) for source in changes.values())


@pytest.mark.parametrize('empty', ['null', '0', '0.0', 'false', '""', '[]', '{}'])
def test_a_null_or_empty_value_is_never_dropped(empty: str) -> None:
    # A verifier may read a missing key as that value, as in report.get('retries', 0), and
    # then the answer is as right as before.
    changes = _changes(f'{{"A": 7, "patched_in": {empty}, "seen": [{empty}, 2]}}')

    assert not {'drop patched_in', 'drop seen[0]'} & set(changes)
    assert {'drop A', 'drop seen', 'drop seen[1]'} <= set(changes)


def test_a_string_gets_a_wrong_value_of_the_same_shape() -> None:
    respelled = 'each letter and digit replaced by the next'
    names = '{"total": 18, "names": ["alice", "bob"]}'
    assert _changes(names)[f'names[0]: {respelled}'] == names.replace('alice', 'bmjdf')
    # z and 9 start over, and what is no ASCII letter or digit stays as it is.
    assert _changes('{"who": "Zoë, 9 a.m."}')[f'who: {respelled}'] == '{"who": "Apë, 0 b.n."}'
    # An escape stays an escape. Half of a pair of surrogates can be written no other way.
    assert _changes('{"who": "Zo\\u00eb"}')[f'who: {respelled}'] == '{"who": "Ap\\u00eb"}'
    assert _changes('{"who": "x\\ud83d"}')[f'who: {respelled}'] == '{"who": "y\\ud83d"}'
    # A cell of a table keeps its quotes.
    table = _changes('name,n\n"Lee, K",7\n', 'totals.csv')
    assert table[f'row 2 name: {respelled}'] == 'name,n\n"Mff, L",7\n'


def test_json_rows_trade_one_field_at_a_time() -> None:
    rows = '[{"k": "A", "v": 7}, {"k": "B", "v": 11}, {"k": "B", "v": 12}]'
    changes = _changes(rows)

    assert 'swap [0].k and [1].k' in changes and 'swap [0].v and [1].v' in changes
    # The last two rows differ in v alone, so a swap would only make them change places.
    assert not any(what.startswith('swap [1]') for what in changes)
    passed_along = '[{"k": "A", "v": 7}, {"k": "B", "v": 21}, {"k": "B", "v": 2}]'
    assert changes['redistribute [1].v and [2].v (+10, -10)'] == passed_along
    assert 'drop [1]' in changes and '[2].v: 12 -> 22' in changes
    # Rows may be arrays, or sit under keys that tell them apart.
    assert _changes('[["A", 7], ["B", 11]]')['swap [0][1] and [1][1]'] == '[["A", 11], ["B", 7]]'
    keyed = _changes('{"A": {"v": 7}, "B": {"v": 7}}')
    assert keyed['redistribute A.v and B.v (+1, -1)'] == '{"A": {"v": 8}, "B": {"v": 6}}'


def test_numbers_in_a_json_array_pass_a_step_along_and_never_swap() -> None:
    # The order of a list may not matter, and then a swap would be no change at all.
    assert _changes('[3, 5, "x"]') == {
        'redistribute [0] and [1] (+1, -1)': '[4, 4, "x"]',
        '[0]: 3 -> 4': '[4, 5, "x"]',
        'drop [0]': '[5, "x"]',
        '[1]: 5 -> 6': '[3, 6, "x"]',
        'drop [1]': '[3, "x"]',
        'drop [2]': '[3, 5]',
        'empty [2]': '[3, 5, ""]',
        '[2]: each letter and digit replaced by the next': '[3, 5, "y"]',
    }
    # A step from the 5 to the 4 would only make them change places, so it goes back.
    assert _changes('[4, 5]')['redistribute [0] and [1] (-1, +1)'] == '[3, 6]'
    parallel = _changes('{"accounts": ["A", "B"], "totals": [7, 11]}')
    kept_total = '{"accounts": ["A", "B"], "totals": [8, 10]}'
    assert parallel['redistribute totals[0] and totals[1] (+1, -1)'] == kept_total


@pytest.mark.parametrize(
    ('number', 'wrong'),
    [
        ('7', '8'),
        ('-5', '-4'),
        ('0.0', '1.0'),
        ('0.25', '1.25'),
        ('3.14', '4.14'),
        # One more would sit inside a verifier's tolerance, or be lost in a float.
        ('5120', '6120'),
        ('48211.37', '58211.37'),
        ('10000000000000000', '20000000000000000'),
        ('123456789012345678901234567890', '223456789012345678901234567890'),
        ('6.022e23', '7.022E+23'),
    ],
)
def test_a_number_goes_up_by_one_in_its_first_digit_and_by_at_least_one(
    number: str, wrong: str
) -> None:
    assert _changes(f'{{"n": {number}}}')[f'n: {number} -> {wrong}'] == f'{{"n": {wrong}}}'


@pytest.mark.parametrize('number', ['1e400', '1e1000000', '1e-1000000', 'NaN'])
def test_a_number_no_float_can_hold_stays(number: str) -> None:
    # Read as a float it is infinite, zero or no number, and so would any wrong version be.
    assert _moved(f'{{"n": {number}, "ok": true}}', 'n.json') == ['ok: true -> false']


@pytest.mark.parametrize(
    'text',
    [
        '',
        '42',
        '"A"',
        'null',
        '{"A": 7',
        'def f(): return {"A": 7}',
        pytest.param(TOO_DEEP, id='nested too deep'),
    ],
)
def test_only_a_json_object_or_array_gets_json_mutants(text: str) -> None:
    assert json_mutants(text) is None


@pytest.mark.parametrize(
    ('text', 'path'),
    [
        ('{}\n', 'report.json'),
        ('[]', 'rows.csv'),
        ('{"answer": null}', 'answer.json'),
        ('{"sign": "+"}', 'sign.json'),  # no letter or digit to replace
        # Two of these never compare equal, yet swapping them changes nothing.
        ('{"mean": NaN, "std": NaN}', 'stats.json'),
        ('Paris\n', 'answer.txt'),
        ('name\nAnn\nBob\n', 'names.csv'),  # one cell of text on each row is read as lines
    ],
)
def test_a_file_with_values_only_to_drop_or_empty_has_no_wrong_version(
    text: str, path: str
) -> None:
    # An emptied answer says nothing about whether the verifier reads the values.
    assert artifact_mutants(text, path).mutants == []


@pytest.mark.parametrize('path', ['steps.pl', 'query.sql', 'Makefile', 'answer'])
def test_a_file_that_may_be_a_program_has_no_wrong_version(path: str) -> None:
    steps = 'kill 4242\nhead -n 5 a > b\n'

    assert artifact_mutants(steps, path).mutants == []
    assert _moved(steps, 'steps.txt') == [
        'line 1 column 6: 4242 -> 5242',
        'line 2 column 9: 5 -> 6',
    ]
    # JSON is data under any name.
    assert _moved('{"n": 1}', path) == ['n: 1 -> 2']


def test_a_json_mutant_that_reads_as_the_reference_is_left_out() -> None:
    twice = '{"A": 1, "A": 2}'  # read as {"A": 2}, and so is this text without its first key

    assert [mutant.source for mutant in artifact_mutants(twice).mutants] == [
        '{"A": 2, "A": 1}',
        '{"A": 1}',
        '{"A": 1, "A": 3}',
    ]


def test_a_line_of_text_with_no_number_to_change_stays() -> None:
    # No verifier may read a title, and then the report is as right without it.
    report = '# Incident summary\n\nAffected hosts: 3\n'

    assert _changes(report, 'report.md') == {
        'line 3 column 17: 3 -> 4': '# Incident summary\n\nAffected hosts: 4\n',
        'drop line 3': '# Incident summary\n\n',
    }


def test_a_line_whose_numbers_are_all_zero_is_never_dropped() -> None:
    # As for a JSON key that holds 0: a verifier may read a missing count as 0.
    changes = _changes('total: 42\nerrors: 0\nlost: 0 of 0.00\n', 'report.txt')

    assert 'drop line 1' in changes
    assert not {'drop line 2', 'drop line 3'} & set(changes)
    assert 'line 2 column 9: 0 -> 1' in changes


def test_text_moves_each_number_and_drops_the_line_it_is_on() -> None:
    text = 'Total: 42.\nSeen 2026-12-03 from 203.0.113.42 (v2), 1,234 rows, 50%\n\n-5 left'

    assert _changes(text, 'answer.txt') == {
        'drop line 1': text.partition('\n')[2],
        'line 1 column 8: 42 -> 52': text.replace('42.', '52.'),
        'drop line 2': 'Total: 42.\n\n-5 left',
        'line 2 column 53: 50 -> 60': text.replace('50%', '60%'),
        'line 4 column 1: -5 -> -4': text.replace('-5', '-4'),
        # The last line goes with the line break before it: the text has none after it.
        'drop line 4': text.removesuffix('\n-5 left'),
    }


def test_lines_of_json_and_markdown_are_text_in_which_nothing_trades() -> None:
    rows = _changes('{"k": "A", "v": 7}\n{"k": "B", "v": 11}\n', 'rows.jsonl')
    assert list(rows) == [
        'drop line 1',
        'line 1 column 17: 7 -> 8',
        'drop line 2',
        'line 2 column 17: 11 -> 21',
    ]
    assert _moved('# Totals\n\n| A | 7 |\n', 'report.md') == ['line 3 column 7: 7 -> 8']


def test_text_leaves_alone_a_number_that_is_part_of_something_else() -> None:
    units = 'weight 12kg, range 3-5, ratio 1/2, at 12:30, count:42\n'
    assert _moved(units) == ['line 1 column 52: 42 -> 52']
    # A number that only counts its line is no data.
    assert _moved('1. Paris 3\n2) London 5\n') == [
        'line 1 column 10: 3 -> 4',
        'line 2 column 11: 5 -> 6',
    ]
    # Each number of a list is found, and two equal ones on a line are told apart.
    assert _moved('1,2 and 2\n') == [
        'line 1 column 1: 1 -> 2',
        'line 1 column 3: 2 -> 3',
        'line 1 column 9: 2 -> 3',
    ]
