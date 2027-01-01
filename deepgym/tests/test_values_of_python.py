"""A ``Decimal``, a date and other values of Python's own modules cross as themselves, from the
answer to the verifier and from the verifier to the answer."""

from __future__ import annotations

import signal
import zoneinfo
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import NoReturn
from uuid import UUID
from zoneinfo import ZoneInfo

import pytest

from deepgym import DeepGym
from deepgym import solution_runtime as runtime
from deepgym.models import Environment

_ANSWER = """
from datetime import datetime, timedelta, tzinfo
from decimal import Decimal
from fractions import Fraction
from zoneinfo import ZoneInfo

class Money(Decimal):
    def cents(self):
        return int(self * 100)

class Ship(tzinfo):
    def utcoffset(self, when):
        return timedelta(minutes=-7)

def echo(value):
    return value

def told(value):
    return type(value).__name__, repr(value)

def inside(value):
    return [value], (value, {value}), {value: {'at': value}}

def at_sea():
    return datetime(2024, 1, 2, tzinfo=Ship())

def in_berlin():
    return datetime(2024, 10, 27, 2, 30, tzinfo=ZoneInfo('Europe/Berlin'), fold=1)

def shifted(bits):
    return Fraction(1, 1 << bits)

def third():
    import numpy
    return Fraction(numpy.int64(1), 3)
"""
_HOUR = timedelta(hours=1)
_BERLIN = ZoneInfo('Europe/Berlin')
_VALUES = [
    Decimal('1234.50'),
    Decimal('-0'),
    Decimal('1E+30'),
    Decimal('Infinity'),
    Decimal(0.1),
    Decimal(5e-324),
    Decimal('7' * 131_000),
    Decimal('1E-131000'),
    Fraction(-22, 7),
    Fraction(10**300 + 1, 3**500),
    UUID(int=7),
    date(2024, 2, 29),
    datetime(2024, 1, 2),
    datetime(2024, 10, 27, 2, 30, 5, 678901, fold=1),
    datetime(2024, 1, 2, tzinfo=timezone.utc),
    datetime(2024, 1, 2, tzinfo=timezone(-_HOUR)),
    datetime(2024, 1, 2, tzinfo=timezone(_HOUR, 'CET')),
    datetime(2024, 10, 27, 2, 30, tzinfo=_BERLIN, fold=1),
    time(23, 59, 1, 5),
    time(1, tzinfo=_BERLIN, fold=1),
    timedelta(-1, 86399, 999999),
    timezone(timedelta(0), 'Z'),
    _BERLIN,
]


@pytest.fixture
def solution(tmp_path: Path) -> runtime._RemoteModule:
    (path := tmp_path / 'answer.py').write_text(_ANSWER)
    return runtime.load_solution(str(path))


@pytest.mark.parametrize('value', _VALUES, ids=lambda value: repr(value)[:60])
def test_a_value_goes_and_comes_as_itself(solution: runtime._RemoteModule, value: object) -> None:
    """Its repr tells what ``==`` doesn't: trailing zeros, the fold and the name of a zone."""
    assert solution.told(value) == (type(value).__name__, repr(value))
    assert repr(solution.echo(value)) == repr(value)
    assert solution.inside(value) == ([value], (value, {value}), {value: {'at': value}})


@pytest.mark.parametrize('text', ['NaN', '-NaN12', 'sNaN'])
def test_so_does_what_is_no_number(solution: runtime._RemoteModule, text: str) -> None:
    assert repr(solution.echo(Decimal(text))) == f"Decimal('{text}')"


@pytest.mark.parametrize('zone', [timezone.utc, _BERLIN], ids=str)
def test_a_zone_is_the_very_object_that_the_verifier_has(
    solution: runtime._RemoteModule, zone: timezone | ZoneInfo
) -> None:
    """Python compares two times in one zone by their clocks, and ``is`` is a usual check."""
    assert solution.echo(datetime(2024, 1, 2, tzinfo=zone)).tzinfo is zone


def test_an_object_of_a_subclass_keeps_its_methods(solution: runtime._RemoteModule) -> None:
    assert solution.Money('1.50').cents() == 150
    assert solution.at_sea().isoformat() == '2024-01-02T00:00:00-00:07'


def test_a_fraction_of_numpys_numbers(solution: runtime._RemoteModule) -> None:
    pytest.importorskip('numpy')

    assert solution.third() == Fraction(1, 3)


@pytest.mark.parametrize(
    ('file', 'first'), [('fractions.py', ''), ('answer.py', 'import fractions\n')]
)
def test_a_class_of_that_name_of_the_answers_own_keeps_its_methods(file: str, first: str) -> None:
    """The runtime loads none of these modules by itself, or it would refuse such a file."""
    lines = ['class Fraction:', '    numerator = denominator = 2', '    def half(self): return 1']

    assert runtime.load_files({file: first + '\n'.join(lines)}, file).Fraction().half()


def test_in_a_zone_that_the_judge_does_not_know_it_stays_with_the_answer(
    solution: runtime._RemoteModule, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unknown(key: str) -> NoReturn:
        raise zoneinfo.ZoneInfoNotFoundError(key)

    monkeypatch.setattr(zoneinfo, 'ZoneInfo', unknown)

    assert solution.in_berlin().isoformat() == '2024-10-27T02:30:00+01:00'


def test_an_alarm_of_the_verifiers_own_rings_while_a_zone_is_made(
    solution: runtime._RemoteModule, monkeypatch: pytest.MonkeyPatch
) -> None:
    def late(*_: object) -> NoReturn:
        raise TimeoutError('my own')

    monkeypatch.setattr(zoneinfo, 'ZoneInfo', lambda key: signal.raise_signal(signal.SIGALRM))
    previous = signal.signal(signal.SIGALRM, late)
    try:
        with pytest.raises(TimeoutError, match='my own'):
            solution.in_berlin()
    finally:
        signal.signal(signal.SIGALRM, previous)


@pytest.mark.parametrize('text', ['1E+999999999', '1E-999999999', '7' * 131_073])
def test_a_giant_number_stays_with_the_answer(solution: runtime._RemoteModule, text: str) -> None:
    """``int()`` of it could take the judge for ever."""
    number = solution.Decimal(text)

    assert not isinstance(number, Decimal)
    assert number.adjusted() == Decimal(text).adjusted()
    with pytest.raises(TypeError, match='cannot send Decimal'):
        solution.echo(Decimal(text))


def test_so_does_a_giant_fraction(solution: runtime._RemoteModule) -> None:
    assert solution.shifted(400_000) == Fraction(1, 1 << 400_000)
    assert solution.shifted(500_000).as_integer_ratio() == (1, 1 << 500_000)


@pytest.mark.parametrize(
    ('said', 'error'),
    [
        (['Decimal', '1E+999999999'], ValueError),
        (['Decimal', '1e999999999'], ValueError),
        (['Decimal', '7' * 131_073], ValueError),
        (['Decimal', 'x'], ArithmeticError),
        (['Decimal', [0, [1], 999_999_999]], TypeError),
        (['Fraction', '1E+131000'], TypeError),
        (['Fraction', {'$v': ['Decimal', '1E-131000']}], TypeError),
        (['Fraction', 1, 1 << 500_000], ValueError),
        (['Path', '/'], LookupError),
        (['date', 2024, 13, 1], ValueError),
    ],
    ids=lambda row: str(row)[:40],
)
def test_a_reply_that_makes_no_such_value_is_an_error(said: list, error: type) -> None:
    """Whatever the process of the answer writes."""
    with pytest.raises(error):
        runtime._decode({'$v': said}, lambda tag: tag)


@pytest.mark.parametrize(
    ('answer', 'score'),
    [
        ('sum(prices)', 1.0),
        ('float(sum(prices))', 1.0),
        ('Fraction(sum(prices))', 1.0),
        ('sum(prices) + Decimal("0.01")', 0.0),
        ('str(sum(prices))', 0.0),
    ],
)
def test_a_verifier_compares_it_as_plain_python_does(answer: str, score: float) -> None:
    gym = Environment(
        task='Add up the prices.',
        verifier_code="""
import math
from decimal import Decimal
from deepgym_solution import load_solution
total = load_solution(solution_path).total([Decimal('1.10'), Decimal('2.20')])
assert math.isclose(total, 3.3) and round(total) == 3
return 1.0
""",
    )
    head = 'from decimal import Decimal\nfrom fractions import Fraction\n'

    result = DeepGym(mode='local').run(gym, f'{head}def total(prices): return {answer}\n')

    assert result.score == score
