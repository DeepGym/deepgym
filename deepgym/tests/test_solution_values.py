"""What a verifier can give an answer and get from it: its values, its names and its objects."""

from __future__ import annotations

import copy
from enum import Enum
from math import inf, nan
from pathlib import Path

import pytest

from deepgym import solution_runtime as runtime

_ANSWER = """
from enum import Enum

__wrapped__ = _rate = 3

def echo(value):
    return value

def parts(number):
    return type(number).__name__, number.real.hex(), number.imag.hex()

def _sum(items):
    return sum(items)

class Equal(complex):
    def __eq__(self, other):
        return True

    def size(self):
        return abs(self)

class complex128(complex):
    __module__ = 'numpy'
    ndim = 0

    def item(self):
        return complex(self)

class Status(str, Enum):
    OK = 'ok'

DEFAULT = Status.OK

def statuses():
    return Status.OK, [Status.OK], {Status.OK: 1}, {1: Status.OK}

class Job:
    def status(self):
        return Status.OK

class Page(str):
    def __str__(self):
        return self

class Price(str):
    def __str__(self):
        return '$' + self

class Lazy:
    __class__ = str

    def __str__(self):
        return 'ok'
"""
_NUMBERS = [
    1j,
    -2.5 + 0.1j,
    complex(-0.0, 0.0),
    complex(0.0, -0.0),
    complex(nan, -inf),
    1e300 - 5e-324j,
]


@pytest.fixture
def solution(tmp_path: Path) -> runtime._RemoteModule:
    (path := tmp_path / 'answer.py').write_text(_ANSWER)
    return runtime.load_solution(str(path))


@pytest.mark.parametrize(
    'value',
    [*_NUMBERS, _NUMBERS, ([1j], ({'at': (2j, None)},)), {3j: {4j}, (5j,): frozenset({-6j})}],
    ids=repr,
)
def test_a_complex_number_goes_and_comes_by_its_value(
    solution: runtime._RemoteModule, value: object
) -> None:
    """Its repr tells -0.0 from 0.0, and is the same for two nan."""
    assert repr(solution.echo(value)) == repr(value)


@pytest.mark.parametrize('number', _NUMBERS, ids=repr)
def test_an_answer_gets_both_parts_of_a_complex_number(
    solution: runtime._RemoteModule, number: complex
) -> None:
    assert solution.parts(number) == ('complex', number.real.hex(), number.imag.hex())


def test_an_object_of_the_answers_own_class_keeps_its_methods(
    solution: runtime._RemoteModule,
) -> None:
    number = solution.Equal(3, 4)

    assert number.size() == 5.0
    assert number != 3 + 4j  # Its own equality is never asked.


def test_a_complex_number_of_numpys_comes_as_a_plain_one(solution: runtime._RemoteModule) -> None:
    assert solution.complex128(3, 4) == 3 + 4j


@pytest.mark.parametrize(
    'said', [{'$c': [1.0]}, {'$c': [1.0, 2.0, 3.0]}, {'$c': '12'}, {'$later': [1.0, 2.0]}], ids=repr
)
def test_a_value_that_this_version_cannot_read_is_an_error(said: dict) -> None:
    """So is a kind of value that only a later version sends: nothing is made up for it."""
    with pytest.raises((TypeError, ValueError)):
        runtime._decode(said, lambda tag: tag)


def test_a_name_with_an_underscore_is_there_for_who_asks_for_it(
    solution: runtime._RemoteModule,
) -> None:
    assert solution._sum([1, 2]) == 3
    assert solution._rate == 3
    assert not hasattr(solution, '_other')
    for names in (dir(solution), runtime.solution_namespace(solution)):
        assert 'echo' in names
        assert not [name for name in names if name.startswith('_')]


def test_a_name_that_python_itself_looks_for_is_never_the_answers(
    solution: runtime._RemoteModule,
) -> None:
    assert not hasattr(solution, '__wrapped__')
    assert copy.copy(solution).echo(1) == 1


class Status(str, Enum):
    """One of the verifier's own."""

    OK = 'ok'


@pytest.mark.parametrize(
    'value', [Status.OK, [Status.OK], {Status.OK: 1}, {1: Status.OK}, ({Status.OK},)], ids=repr
)
def test_an_answer_gets_a_text_enum_by_its_value(
    solution: runtime._RemoteModule, value: object
) -> None:
    assert solution.echo(value) == value


def test_a_text_enum_of_the_answers_comes_by_its_value(solution: runtime._RemoteModule) -> None:
    """Not by its name, which is what `str()` gives for it."""
    assert solution.Status('ok') == solution.DEFAULT == solution.Job().status() == 'ok'
    assert repr(solution.statuses()) == "('ok', ['ok'], {'ok': 1}, {1: 'ok'})"


@pytest.mark.parametrize('kind', ['Page', 'Price'])
def test_a_text_comes_as_what_it_holds(solution: runtime._RemoteModule, kind: str) -> None:
    """Whatever its class writes for it: itself, as the safe texts of Django's do, or another."""
    assert repr(getattr(solution, kind)('5')) == "'5'"


def test_an_object_that_stands_in_for_a_text_comes_as_that(
    solution: runtime._RemoteModule,
) -> None:
    """As a `LocalProxy` of Werkzeug's does."""
    assert solution.Lazy() == 'ok'
