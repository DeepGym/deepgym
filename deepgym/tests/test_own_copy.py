"""What ``deepgym check`` says of a verifier that looks at its own list for a change.

Each verifier here also runs, with a stand-in for the answer that gets copies as in a sandbox. So
a test shows that the comparison can differ, or that it can't, and not only what is said of it.
"""

import ast
import copy
import sys
from collections.abc import Callable
from inspect import getmembers, ismethod
from textwrap import dedent, indent
from types import ModuleType, SimpleNamespace

import pytest

from deepgym.factory.own_copy import compared_after_a_call
from tests.list_change_verifiers import CHANGED
from tests.own_copy_lookalikes import LOOKALIKES
from tests.own_copy_slips import LISTS, READINGS, SLIPS, WHOLE, slip
from tests.own_copy_verifiers import OTHER_WAYS


class _Answer:
    """An answer that gets copies. A bad one chooses a place that is taken, spoils what it is
    given, and says the opposite."""

    def __init__(self, *, bad: bool) -> None:
        self._bad = bad
        self._last: object = None

    def move(self, _: object) -> int:
        return 2 if self._bad else 0

    def same(self, one: object, other: object) -> bool:
        return (one == other) is not self._bad

    def is_so(self, _: object) -> bool:
        return self._bad

    def seen(self, rows: list[int]) -> bool:
        again, self._last = rows == self._last, copy.copy(rows)
        return again is not self._bad

    def ordered(self, rows: list[int]) -> list[int]:
        return self._spoil(rows, sorted(rows))

    def flat(self, rows: list[list[int]]) -> list[int]:
        return self._spoil(rows, [one for row in rows for one in row])

    def insert(self, rows: list[int], one: int) -> list[int]:
        return self._spoil(rows, [*rows, one])

    def table(self) -> dict[str, list]:
        return {'a': []}

    def basket(self) -> SimpleNamespace:
        return SimpleNamespace(load=_with_copies(self.ordered))

    def _spoil(self, rows: list, result: list[int]) -> list[int]:
        if self._bad:
            rows.clear()
        return result


def _with_copies(function: Callable) -> Callable:
    return lambda *args, **more: function(*copy.deepcopy(args), **copy.deepcopy(more))


def _verifier(body: str) -> str:
    return (
        'import copy, io, json, random\nfrom deepgym_solution import load_solution\n\n\n'
        'def verify(path):\n    sol = load_solution(path)\n    log, seen, box = [], set(), {}\n'
        + indent(dedent(body).strip(), '    ')
    )


def _score(source: str, monkeypatch: pytest.MonkeyPatch, *, bad: bool) -> float:
    parts = getmembers(_Answer(bad=bad), ismethod)
    module = ModuleType('deepgym_solution')
    answer = SimpleNamespace(**{name: _with_copies(part) for name, part in parts})
    module.load_solution = module.load_files = lambda *_: answer
    monkeypatch.setitem(sys.modules, 'deepgym_solution', module)
    space: dict[str, Callable[[str], float]] = {}
    exec(compile(source, 'verifier.py', 'exec'), space)
    return space['verify']('solution.py')


def _named(source: str, *, in_place: bool = False) -> list[tuple[str, int]]:
    return list(compared_after_a_call(ast.parse(source), in_place=in_place))


@pytest.mark.parametrize(
    'body',
    [
        *(
            f'{made}before = copy.deepcopy(board)\nat = sol.move(board)\n{change}\n'
            'return float(board != before)'
            for made, change in CHANGED
        ),
        *(pytest.param(body, id=name) for name, body in (OTHER_WAYS | LOOKALIKES).items()),
    ],
)
def test_a_comparison_that_can_differ_is_not_named(
    body: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _verifier(body)

    assert _score(source, monkeypatch, bad=False) == 1.0
    assert _score(source, monkeypatch, bad=True) == 0.0
    assert _named(source) == _named(source, in_place=True) == []


@pytest.mark.parametrize(
    ('body', 'name'),
    [
        *((body, 'rows') for body in SLIPS),
        *((slip(then=f'got = {reading}'), 'rows') for reading in READINGS),
        *((slip(made=f'rows = {made}'), 'rows') for made in LISTS),
        (slip(asked='sol.ordered(before)'), 'before'),
        *WHOLE,
    ],
)
def test_a_comparison_that_never_differs_is_named(
    body: str, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _verifier(body)
    line = next(n for n, text in enumerate(source.splitlines(), 1) if '# here' in text)

    assert _score(source, monkeypatch, bad=True) == 1.0  # though the answer spoiled its input
    assert _named(source) == _named(source, in_place=True) == [(name, line)]


def test_a_list_at_the_top_of_the_verifier_is_named() -> None:
    body = 'sol.ordered(ROWS)\nreturn float(ROWS == BEFORE)'
    source = f'ROWS = [3, 1, 2]\nBEFORE = list(ROWS)\n{_verifier(body)}'

    assert _named(source) == [('ROWS', len(source.splitlines()))]


@pytest.mark.parametrize(
    'deep', [' + '.join(['1'] * 1500), f'sol{".part" * 1500}'], ids=['sum', 'attributes']
)
def test_nothing_is_said_where_the_code_nests_too_deep(deep: str) -> None:
    assert _named(_verifier(slip(then=f'size = {deep}'))) == []


def test_nothing_is_said_where_an_import_can_bring_any_name() -> None:
    source = _verifier(slip())

    assert _named(source)
    assert _named(f'from math import *\n{source}') == []


@pytest.mark.parametrize(
    'body',
    [
        'rows = [3, 1, 2]\nsol.ordered(rows)\nreturn float(rows == [1, 2, 3])  # here',
        'from typing import List\ndef right(rows: List[int], want: List[int]):\n'
        '    sol.ordered(rows)\n    assert rows == want  # here\n'
        'right([3, 1, 2], [1, 2, 3])\nreturn 1.0',
        'for rows, want in [([3, 1, 2], [1, 2, 3])]:\n    sol.ordered(rows)\n'
        '    if want != rows:  # here\n        return 0.0\nreturn 1.0',
        'def in_order(rows):\n    if not rows:\n        return []\n'
        '    return [min(rows), *in_order(sorted(rows)[1:])]\n'
        'rng = random.Random(3)\nrows = [rng.randint(0, 9) for _ in range(6)]\n'
        'want = in_order(copy.copy(rows))\nsol.ordered(rows)\nreturn float(rows == want)  # here',
        'from random import choice\nrows = [choice([3, 1]) for _ in range(6)]\nsol.ordered(rows)\n'
        "return float(rows == json.loads('[1, 2, 3]'))  # here",
    ],
)
def test_a_list_that_the_answer_should_fill_is_named_only_if_the_reference_fails(body: str) -> None:
    source = _verifier(body)
    line = next(n for n, text in enumerate(source.splitlines(), 1) if '# here' in text)

    assert _named(source) == []
    assert _named(source, in_place=True) == [('rows', line)]


@pytest.mark.parametrize(
    'body',
    [
        'got = sol.ordered(rows)\nreturn float(rows != got)',
        'got = [sol.ordered(rows)][0]\nsol.ordered(rows)\nreturn float(rows == got)',
        'got = []\ngot.append(sol.ordered(rows))\nsol.ordered(rows)\nreturn float(rows == got[0])',
        'got = str(sol.ordered(rows))\nsol.ordered(rows)\nreturn float(rows == json.loads(got))',
        'got = json.loads(sol.text(rows))\nsol.ordered(got)\nreturn float(got == [1, 2, 3])',
        "sol.ordered(rows)\nreturn float(rows == json.load(open('its_file.json')))",
        'want = []\nif sol.is_so(5):\n    want = [3, 1, 2]\n'
        'sol.ordered(rows)\nreturn float(rows == want)',
        'def want():\n    if sol.is_so(5):\n        return [3, 1, 2]\n    return []\n'
        'sol.ordered(rows)\nreturn float(rows == want())',
        'for want in ([], [3, 1, 2]):\n    if sol.is_so(want):\n        break\n'
        'sol.ordered(rows)\nreturn float(rows == want)',
        'got = sol.ordered(rows)\nreturn float(rows == [1, 2, 3])',
        'sol.ordered(rows)\nrows.sort()\nreturn float(rows == [1, 2, 3])',
        'sol.ordered(rows)\nreturn float(rows == sol.ordered([3, 1, 2]))',
        'sol.ordered([2, 1])\nreturn float(rows == [1, 2, 3])',
        'if rows != [3, 1, 2]:\n    return 0.0\nsol.ordered(rows)\nreturn 1.0',
        'if rows == [1, 2, 3]:\n    raise ValueError\nsol.ordered(rows)\nreturn 1.0',
        'assert rows == [2, 1, 3]\nsol.ordered(rows)\nreturn 1.0',
    ],
)
def test_a_reference_that_fails_makes_no_other_comparison_a_slip(body: str) -> None:
    assert _named(_verifier(f'rows = [3, 1, 2]\n{body}'), in_place=True) == []


@pytest.mark.parametrize(
    'verdict',
    [
        'assert rows == want',
        "if rows != want:\n    raise ValueError(f'got {rows}')\nreturn 1.0",
        'if rows != want:\n    return 0.0\nreturn 1.0',
        'return rows == want',
        'return 1.0 if rows == want else 0.0',
        'return bool(got == 5 and rows == want)',
        'if got != 5 or rows != want:\n    return 0.0\nreturn 1.0',
        "return {'score': 1.0, **box, 'passed': rows == want}",
    ],
)
def test_a_list_to_fill_is_named_where_the_full_score_hangs_on_it(verdict: str) -> None:
    body = f'rows, want = [3, 1, 2], [1, 2, 3]\ngot = 5\nsol.ordered(rows)\n{verdict}'

    assert [name for name, _ in _named(_verifier(body), in_place=True)] == ['rows']


@pytest.mark.parametrize(
    'after',
    [
        'if rows == want:\n    break',
        'if rows != want:\n    continue\nreturn float(sol.total() == 6)',
        'if rows != want:\n    return sol.total()',
        'if rows == want:\n    return 0.0',
        'size = 0 if rows == want else 3',
        'log.append(rows == want)',
        "log.append({'last': rows == want, 'passed': sol.total() == 6})",
        'log.append({**box, rows == want: 5})',
        'return float(rows == want or sol.total() == 6)',
        'if rows != want and sol.total() != 6:\n    return 0.0',
        'return float(rows != want)',
        'def last():\n    return rows == want\nif last():\n    break',
        'def rest():\n    if rows != want:\n        return 0\n    return 5\nlog.append(rest())',
    ],
)
def test_a_comparison_that_only_picks_what_comes_next_is_no_slip(after: str) -> None:
    after = indent(after, '    ')
    body = f'want = [1, 2, 3]\nfor rows in ([3], want):\n    sol.ordered(rows)\n{after}'

    assert _named(_verifier(body), in_place=True) == []
