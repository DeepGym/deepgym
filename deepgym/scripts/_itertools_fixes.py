"""Extract the inputs and oracles of the pinned more-itertools regression tests."""

from __future__ import annotations

import ast
import inspect
import json
import random
import subprocess
import sys
import unittest
from collections.abc import Callable, Iterable, Iterator
from datetime import datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from itertools import permutations
from numbers import Number
from pathlib import Path


def _wire(value: object) -> object:
    # unittest compares numeric values across types, including True and 1.
    if isinstance(value, Number):
        fraction = Fraction(value)
        if fraction.denominator == 1:
            return fraction.numerator
        return {'ratio': [fraction.numerator, fraction.denominator]}
    if isinstance(value, datetime):
        return {'datetime': value.isoformat()}
    if isinstance(value, bytes):
        return {'bytes': list(value)}
    if isinstance(value, tuple):
        return {'tuple': [_wire(item) for item in value]}
    if isinstance(value, list):
        return [_wire(item) for item in value]
    return value


def _bag(value: object) -> list:
    # assertCountEqual ignores order and preserves multiplicities.
    return sorted((_wire(item) for item in value), key=json.dumps)


def _methods(source: str, name: str) -> dict[str, ast.FunctionDef]:
    root = ast.parse(source)
    cls = next(node for node in root.body if isinstance(node, ast.ClassDef) and node.name == name)
    return {node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)}


def _fixture(expr: ast.expr) -> object:
    if isinstance(expr, ast.List):
        return [_fixture(item) for item in expr.elts]
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name):
        constructors = {'datetime': datetime, 'Decimal': Decimal, 'Fraction': Fraction}
        constructor = constructors[expr.func.id]
        if expr.keywords:
            raise ValueError('Unexpected keyword in upstream fixture')
        return constructor(*(ast.literal_eval(arg) for arg in expr.args))
    return ast.literal_eval(expr)


def _range_oracles(methods: list[str]) -> list[dict]:
    """Run the original tests on the fixed checkout. Capture only their expectations."""
    import sys
    from unittest import TestCase

    from tests.test_more import NumericRangeTests

    groups = {}
    assertions = {
        TestCase.assertEqual.__code__: 'equal',
        TestCase.assertIn.__code__: 'in',
        TestCase.assertNotIn.__code__: 'not_in',
        TestCase.assertRaises.__code__: 'raises',
    }

    def capture(frame, event, arg):
        if event != 'call' or frame.f_code not in assertions:
            return
        caller = frame.f_back
        method = caller.f_code.co_name
        if method not in methods or caller.f_globals['__name__'] != 'tests.test_more':
            return
        args = caller.f_locals.get('args', ())
        row = groups.setdefault(
            (method, args), dict(method=method, args=args, expected=[], probes=[])
        )
        kind = assertions[frame.f_code]
        if kind == 'equal':
            expected = frame.f_locals['first']
        elif kind == 'raises':
            expected = {'raises': frame.f_locals['expected_exception'].__name__}
        else:
            expected = kind == 'in'
            if kind == 'not_in':
                row['probes'].append(frame.f_locals['member'])
        row['expected'].append(expected)

    sys.setprofile(capture)
    try:
        for method in methods:
            NumericRangeTests(method).debug()
    finally:
        sys.setprofile(None)
    if {method for method, args in groups} != set(methods):
        raise ValueError('An upstream range test produced no assertion operands')
    return list(groups.values())


def _looked_up(r: object, probes: list) -> list:
    results = []
    for value in probes:
        results.append(value in r)
        try:
            results.append(r.index(value))
        except ValueError:
            results.append({'raises': 'ValueError'})
    return results


def _endless_count() -> Iterator[int]:
    # Endless to any lazy reader: a correct answer reads a few dozen items. An answer that
    # tries to read it all stops here with an error, before filling memory or the time limit.
    yield from range(100_000)
    raise RuntimeError('read 100000 items of an endless input')


def _stopped(function: Callable[..., Iterable], most: int) -> Callable[..., Iterator]:
    # A wrong answer may yield the same items for ever. Reading it stops here with an error,
    # before it fills memory or the time limit.
    def read(*args: object, **kwargs: object) -> Iterator:
        for count, item in enumerate(function(*args, **kwargs)):
            if count == most:
                raise RuntimeError(f'yielded more than {most} items')
            yield item

    return read


def _upstream_test(case: type, name: str) -> str:
    # Statistical upstream tests (SampleTests.test_invariance_*) fail for some draws of the
    # global random module. Seeding it per test gives every run, process and case order the
    # same draws. Imported here: the upstream test module imports a function named random.
    import random

    random.seed(0)
    try:
        case(name).debug()
    except unittest.SkipTest:
        return 'skipped'
    return 'passed'


def _lock_test(case: type, name: str) -> str:
    # The threads of these tests share a lock. One that meets a missing lock raises, and others
    # may read what it did not, so that upstream's own check sees no difference. Here an error in
    # a thread fails the test.
    import threading

    raised = []
    kept, threading.excepthook = threading.excepthook, raised.append
    try:
        outcome = _upstream_test(case, name)
    finally:
        threading.excepthook = kept
    return f'a thread raised {raised[0].exc_type.__name__}' if raised else outcome


class _Truth:
    # A predicate result that is truthy or falsy without being a bool.
    def __init__(self, value: object) -> None:
        self.value = value

    def __bool__(self) -> bool:
        return bool(self.value)


class _Sized:
    # A predicate result whose truth comes from __len__.
    def __init__(self, size: int) -> None:
        self.size = size

    def __len__(self) -> int:
        return self.size


class _LegacySequence:
    # Iterable only through __getitem__: iter() accepts it, the Iterable ABC does not.
    def __init__(self, items: list) -> None:
        self._items = list(items)

    def __getitem__(self, index: int) -> object:
        return self._items[index]

    def __repr__(self) -> str:
        return f'_LegacySequence({self._items!r})'


class _Same:
    # An item that equals anything, as unittest.mock.ANY does.
    def __eq__(self, other: object) -> bool:
        return True


def _counted(items: list[int], most: int) -> list[int]:
    # The same numbers, but all of them raise an error once they have been hashed or compared by
    # == or < more than *most* times together. The orders of nine of them need millions of that,
    # a repair that makes only the distinct ones some hundred.
    looks = 0

    def counting(name: str) -> Callable[..., object]:
        def method(self: int, *other: object) -> object:
            nonlocal looks
            looks += 1
            if looks > most:
                raise RuntimeError(f'hashed or compared the items more than {most} times')
            return getattr(int, name)(self, *other)

        return method

    names = ('__eq__', '__lt__', '__hash__')
    return list(map(type('Counted', (int,), {name: counting(name) for name in names}), items))


def _long_ranges(start: object, step: object, shortest: int) -> list:
    # What len(), `in`, index() and count() say about the last value of 100 ranges, each with
    # *shortest* values of an exact type or a few more. An answer that reads the values one by one
    # stops here with an error, or at the time limit.
    class LongRange(mi.numeric_range):  # noqa: F821
        __iter__ = _stopped(mi.numeric_range.__iter__, 1_000)  # noqa: F821

    rows = set()
    for length in range(shortest, shortest + 100):
        r = LongRange(start, start + length * step, step)
        last = start + (length - 1) * step
        rows.add((len(r) - length, last in r, r.index(last) - length, r.count(last)))
    return [list(row) for row in rows]


def _in_few_steps(read: Callable[[], object], most: int) -> object:
    # What *read* gives. An answer that takes far too long a way there stops here with an error,
    # after *most* lines, calls and returns: soon, and at the same place on every machine.
    import sys

    steps = 0

    def count(*_: object) -> Callable[..., object]:
        nonlocal steps
        steps += 1
        if steps > most:
            raise RuntimeError(f'took more than {most} steps')
        return count

    kept = sys.gettrace()
    sys.settrace(count)
    try:
        return read()
    finally:
        sys.settrace(kept)


def _error_of(read: Callable[[], object]) -> str | None:
    # The error that *read* ends with, if any.
    try:
        read()
    except Exception as error:
        return f'{type(error).__name__}: {error}'
    return None


# What a task's adapter does before its first case. No case reads more than 4,340 permutations
# from a right answer.
ADAPTER_SETUP = {
    561: '\n\nfrom itertools import repeat\n\n\n'
    + '\n\n'.join(map(inspect.getsource, (_Same, _error_of))),
    658: '\n\n' + inspect.getsource(_error_of),
    832: (
        '\n\n'
        + inspect.getsource(_stopped)
        + '\n\nmi.distinct_permutations = _stopped(mi.distinct_permutations, 10_000)\n\n\n'
        + '\n\n'.join(map(inspect.getsource, (_counted, _in_few_steps)))
    ),
    # The checkouts that have the lock tests.
    **{
        issue: '\n\n'.join(['', *map(inspect.getsource, functions)])
        for issue, functions in {
            1152: (_lock_test,),
            1214: (_lock_test, _in_few_steps),
            1247: (_lock_test, _stopped, _long_ranges),
        }.items()
    },
}


def adapter_for(programs: list[str], tests: str = '', setup: str = '') -> str:
    """Observe a case by evaluating its program, without any expected value in the adapter."""
    # The upstream test module relies on postponed annotations.
    return (
        'from __future__ import annotations\n\n'
        'import json\nimport unittest\nfrom collections.abc import Iterator\n'
        'from datetime import datetime, timedelta\n'
        'from decimal import Decimal\nfrom fractions import Fraction\n'
        'from itertools import islice\nfrom numbers import Number\n'
        'import more_itertools as mi\n\n'
        + tests
        + '\n\n'
        + inspect.getsource(_wire)
        + '\n'
        + inspect.getsource(_bag)
        + '\n'
        + inspect.getsource(_looked_up)
        + '\n'
        + inspect.getsource(_endless_count)
        + '\n'
        + inspect.getsource(_upstream_test)
        + '\n'
        + inspect.getsource(_Truth)
        + '\n'
        + inspect.getsource(_Sized)
        + '\n'
        + inspect.getsource(_LegacySequence)
        + setup
        + '\n\ndef observe(case):\n    try:\n        return (\n'
        + ''.join(f'            lambda: {expr},\n' for expr in programs)
        + '        )[case]()\n    except ValueError as exc:\n'
        + "        return {'raises': type(exc).__name__}\n"
    )


def _iterable(rng: random.Random, items: list) -> str:
    """Spell *items* through every iteration protocol: a list, a tuple, an iterator, a
    generator, or an object with only __getitem__."""
    return rng.choice(
        (
            repr(items),
            repr(tuple(items)),
            f'iter({items!r})',
            f'(x for x in {items!r})',
            f'_LegacySequence({items!r})',
        )
    )


# Falsy and empty values, which an answer may mistake for a marker such as "ran out".
_EDGE = (None, False, 0, '', [], ())


def _items(rng: random.Random, values: tuple, size: int) -> list:
    """Draw *size* items from *values*, or from *values* and the edge values half the time."""
    pool = values if rng.random() < 0.5 else values + _EDGE
    return [rng.choice(pool) for _ in range(size)]


def _predicate(rng: random.Random) -> str:
    """A one-argument predicate returning a bool, or a truthy or falsy value of another kind."""
    target = repr(rng.choice((0, 1, 2, 3, *_EDGE)))
    return rng.choice(
        (
            f'lambda x: x == {target}',
            'lambda x: not x',
            'lambda x: x is None',
            'lambda x: x',
            f'lambda x: _Truth(x == {target})',
            f'lambda x: _Sized(int(x == {target}))',
            f'lambda x: [x] if x == {target} else []',
        )
    )


def _split_input(rng: random.Random) -> tuple[str, list]:
    """An iterable of items, or a string read character by character, and its items."""
    if rng.random() < 0.15:
        text = ''.join(rng.choice('ab0 ') for _ in range(rng.randrange(7)))
        return repr(text), list(text)
    items = _items(rng, (0, 1, 2, 3), rng.randrange(8))
    return _iterable(rng, items), items


def _ending_split(rng: random.Random) -> tuple[str, list, str, int]:
    """Items with k matches, maxsplit k and a predicate for the match.

    After the k-th match comes nothing, the boundary the report is about, or a remainder
    that opens with a falsy value an answer might take for the end of the input.
    """
    values = (0, 1, 2, 3, *_EDGE)
    target = rng.choice(values)
    count = rng.randint(1, 3)
    items = [rng.choice([v for v in values if v != target]) for _ in range(rng.randrange(5))]
    for _ in range(count - 1):
        items.insert(rng.randrange(len(items) + 1), target)
    items.append(target)
    if rng.random() < 0.4:
        items += [rng.choice(_EDGE), *(rng.choice(values) for _ in range(rng.randrange(3)))]
    pred = rng.choice(
        (
            f'lambda x: x == {target!r}',
            f'lambda x: _Truth(x == {target!r})',
            f'lambda x: _Sized(int(x == {target!r}))',
        )
    )
    return _iterable(rng, items), items, pred, count


def _split_after_call(rng: random.Random) -> str | None:
    maxsplit = rng.randrange(-1, 5)
    if rng.random() < 0.25:
        # An endless input read through islice, never reaching the unbounded last piece.
        modulus = rng.randint(2, 4)
        maxsplit = maxsplit or 1
        pieces = rng.randint(1, 4 if maxsplit == -1 else maxsplit)
        pred = rng.choice(
            (
                f'lambda x: x % {modulus} == {rng.randrange(modulus)}',
                f'lambda x: x % {modulus}',
                f'lambda x: _Truth(x % {modulus})',
            )
        )
        call = f'islice(mi.split_after(_endless_count(), {pred}, {maxsplit}), {pieces})'
        return f'_wire(list({call}))'
    if rng.random() < 0.3:
        iterable, items, pred, maxsplit = _ending_split(rng)
    else:
        iterable, items = _split_input(rng)
        pred = rng.choice((_predicate(rng), 'lambda x: x.strip() if isinstance(x, str) else x'))
    # No items and maxsplit=0 gave [[]] at this fix and give [] in later upstream versions. Either
    # is right.
    if (items == [1] and maxsplit == 1) or (not items and maxsplit == 0):
        return None
    return f'_wire(list(mi.split_after({iterable}, {pred}, maxsplit={maxsplit})))'


def _split_sibling_call(rng: random.Random) -> str:
    """A call to another split function in the module, which a repair must leave alone."""
    maxsplit = rng.randrange(-1, 5)
    name = rng.choice(('split_at', 'split_before', 'split_when'))
    if name == 'split_when':
        iterable, _ = _split_input(rng)
        pred = rng.choice(
            ('lambda x, y: x != y', 'lambda x, y: x == y', 'lambda x, y: _Truth(x == y)')
        )
        return f'_wire(list(mi.split_when({iterable}, {pred}, {maxsplit})))'
    if rng.random() < 0.4:
        iterable, _, pred, maxsplit = _ending_split(rng)
    else:
        (iterable, _), pred = _split_input(rng), _predicate(rng)
    keep = f', keep_separator={rng.random() < 0.5}' if name == 'split_at' else ''
    return f'_wire(list(mi.{name}({iterable}, {pred}, {maxsplit}{keep})))'


def _split_family_call(rng: random.Random) -> str | None:
    return (_split_after_call if rng.random() < 0.7 else _split_sibling_call)(rng)


def _zip_broadcast_call(rng: random.Random) -> str | None:
    objects = []
    for _ in range(rng.randint(1, 4)):
        kind = rng.randrange(5)
        if kind == 0:
            objects.append(repr(rng.choice((*range(9), None))))
        elif kind == 1:
            objects.append(repr(rng.choice(('ab', '', b'xy'))))
        else:
            items = _items(rng, tuple(range(9)), rng.randrange(4))
            objects.append(_iterable(rng, items))
    # Vary both keyword-only parameters; leaving one out uses its default.
    keywords = {}
    if rng.random() < 0.5:
        keywords['scalar_types'] = rng.choice(
            ('None', '()', '(str,)', '(str, bytes)', '(tuple,)', '(list, tuple)', '(int,)')
        )
    if rng.random() < 0.85:
        keywords['strict'] = repr(rng.random() < 0.75)
    reported = ('[1, 2], [3]', '[1, 2], [3], [4]', '[1, 2], [3, 4], [5]')
    if keywords == {'strict': 'True'} and ', '.join(objects) in reported:
        return None
    if rng.random() < 0.15:
        objects.insert(rng.randrange(len(objects) + 1), '_endless_count()')
    arguments = ', '.join([*objects, *(f'{key}={value}' for key, value in keywords.items())])
    call = f'mi.zip_broadcast({arguments})'
    if '_endless_count()' in objects:
        call = f'islice({call}, {rng.randint(0, 3)})'
    return f'_wire(list({call}))'


def _zip_equal_call(rng: random.Random) -> str:
    """A zip_equal call: the fix moved its length check into a helper zip_broadcast shares."""
    iterables = [
        _iterable(rng, _items(rng, tuple(range(9)), rng.randrange(4)))
        for _ in range(rng.randint(1, 4))
    ]
    return f'_wire(list(mi.zip_equal({", ".join(iterables)})))'


def _zip_family_call(rng: random.Random) -> str | None:
    return (_zip_broadcast_call if rng.random() < 0.75 else _zip_equal_call)(rng)


def _spell(value: object) -> str:
    """Python source for *value*, with datetime and timedelta in the adapter's own names."""
    if isinstance(value, datetime):
        fields = (value.year, value.month, value.day, value.hour, value.minute, value.second)
        return f'datetime{fields!r}'
    if isinstance(value, timedelta):
        return f'timedelta(seconds={value.total_seconds()!r})'
    if isinstance(value, list):
        return '[' + ', '.join(_spell(item) for item in value) + ']'
    if isinstance(value, tuple):
        return '(' + ', '.join(_spell(item) for item in value) + (',)' if len(value) == 1 else ')')
    return repr(value)


def _range_args(rng: random.Random) -> tuple:
    """numeric_range arguments of one numeric type, or datetimes with a timedelta step."""
    kind = rng.choice((int, float, Fraction, Decimal, bool, datetime))
    if kind is bool:  # False and True are the int values 0 and 1
        args = [rng.choice((False, True)) for _ in range(rng.randint(1, 3))]
        return (*args[:2], True) if len(args) == 3 else tuple(args)
    if kind is datetime:  # numeric_range accepts datetimes as start and stop only
        start = datetime(2019, 1, 1) + timedelta(days=rng.randrange(-3, 4))
        stop = start + timedelta(hours=rng.randrange(-72, 73))
        step = timedelta(hours=rng.choice((-24, -6, -1, 1, 6, 24)))
        return (start, stop) if rng.random() < 0.3 else (start, stop, step)
    halves = kind is not int and rng.random() < 0.5
    args = [kind(rng.randrange(-6, 7)) / (2 if halves else 1) for _ in range(rng.randint(1, 3))]
    if kind is int:
        args = [int(value) for value in args]
    if len(args) == 3 and args[2] == 0:
        args[2] = kind(rng.choice((-3, -2, -1, 1, 2, 3)))
    return tuple(args)


def _reversed_call(rng: random.Random) -> str | None:
    args = _range_args(rng)
    # numeric_range(0) is the report's call; these spellings build the same range.
    if args in {(0,), (0, 0), (0, 0, 1)}:
        return None
    call = f'reversed(mi.numeric_range(*{_spell(args)}))'
    # The range() of the report gives an iterator, for an empty range too.
    if rng.random() < 0.5:
        return f'_wire((lambda values: [next(values, None), *values])({call}))'
    return f'_wire(list({call}))'


# The first value and the unit that _equality_call counts in, for each type a range can have.
_UNITS = (
    (0, 1),
    (0.0, 0.5),
    (Fraction(0), Fraction(1, 2)),
    (Decimal(0), Decimal('0.5')),
    (datetime(2019, 1, 1), timedelta(hours=6)),
)


def _from_start(rng: random.Random, zero: object, unit: object, start: int, length: int) -> tuple:
    """numeric_range arguments for *length* values in either direction. The step can be wider
    than the whole range if that holds one value."""
    sign, step = rng.choice((1, -1)), rng.randint(1, 3)
    width = length * step
    if length == 1:
        step = rng.randint(width, width + 4)
    return zero + start * unit, zero + (start + sign * width) * unit, sign * step * unit


def _range_pair(rng: random.Random, kind: str, units: list[tuple], start: int) -> list[tuple]:
    """The arguments of two ranges that a wrong == or hash() may mix up."""
    if kind == 'any two':
        return [_range_args(rng), _range_args(rng)]
    if kind == 'same ends':  # start, stop and last value agree, the values between do not
        stop, steps = rng.choice((7, -7)), rng.sample((1, 2, 3, 6), 2)
        return [
            (zero + start * unit, zero + (start + stop) * unit, stop // 7 * step * unit)
            for (zero, unit), step in zip(units, steps, strict=True)
        ]
    if kind == 'two starts':  # as many values in both, and either the last one or the step agrees
        length, lasts = rng.randint(1, 3), (start, start)
        steps = rng.sample((1, 2, 3, -1, -2, -3), 2)
        if length == 1 or rng.random() < 0.5:
            lasts, steps = (start, start + rng.randint(1, 3)), steps[:1] * 2
        return [
            (zero + (last - (length - 1) * step) * unit, zero + (last + step) * unit, step * unit)
            for (zero, unit), last, step in zip(units, lasts, steps, strict=True)
        ]
    # Both from the same start. With one length for both, only the step tells them apart.
    lengths = {
        'one each': [1, 1],
        'three each': [3, 3],
        'one and more': rng.sample((1, rng.randint(2, 4)), 2),
    }[kind]
    return [
        _from_start(rng, *unit, start, length) for unit, length in zip(units, lengths, strict=True)
    ]


def _equality_call(rng: random.Random) -> str | None:
    start = rng.randrange(-5, 6)
    kind = rng.choice(
        ('one each', 'one each', 'three each', 'one and more', 'same ends')
        + ('two starts', 'any two', 'not a range', 'repr')
    )
    # One type for both, or the same halves in two types: 0.5 == Fraction(1, 2).
    units = [rng.choice(_UNITS)] * 2 if rng.random() < 0.8 else rng.sample(_UNITS[1:4], 2)
    if kind == 'repr':  # the step of a single value has no effect, but it is still shown
        return f'repr(mi.numeric_range(*{_spell(_from_start(rng, *units[0], start, 1))}))'
    if kind == 'not a range':  # never equal to one, also if the values are the same
        args = _from_start(rng, *units[0], start, rng.randint(1, 3))
        if rng.random() < 0.3:
            args = (0, rng.randint(1, 3))
        others = 'list(a), tuple(a), range(len(a)), next(iter(a)), None'
        read = f'[(a == b, a != b, b == a) for b in ({others})]'
        return f'_wire((lambda a: {read})(mi.numeric_range(*{_spell(args)})))'
    pair = _range_pair(rng, kind, units, start)
    if set(pair) <= {(2, 3, 1), (2, 3, 5)}:
        return None
    # Two steps can have the same hash, as -1 and -2 do. A repair that forgets hash() would pass
    # there by chance.
    steps = {args[2:] for args in pair}
    if len(steps) > len(set(map(hash, steps))):
        return None
    return _compared(pair)


def _compared(pair: list[tuple]) -> str:
    left, right = (f'mi.numeric_range(*{_spell(args)})' for args in pair)
    # Unequal ranges may share a hash.
    return f'(lambda a,b: [a == b, a != b or hash(a) == hash(b)])({left}, {right})'


def _step_alone_calls() -> list[str]:
    """Two ranges from one start, with one, two or three values each, in every type and both
    directions. Only the step tells them apart. For one value each it must not."""
    return [
        _compared([(zero, zero + length * step * unit, step * unit) for step in (sign, 3 * sign)])
        for zero, unit in _UNITS
        for sign in (1, -1)
        for length in (1, 2, 3)
    ]


def _permutations_call(rng: random.Random) -> str | None:
    if rng.random() < 0.15:  # a string is an iterable of its characters
        text = ''.join(rng.choice('ab+') for _ in range(rng.randrange(5)))
        items, iterable = list(text), repr(text)
    elif rng.random() < 0.1:  # equal items of two types beside one that has no hash
        equal = rng.choice(((0, False), (1, True)))
        items = rng.sample([*equal, rng.choice(([], [1])), rng.choice(('a', (1,), 2))], 4)
        iterable = _iterable(rng, items)
    else:
        # Two of the tuples cannot be compared either, nor can two dicts.
        values = (0, 1, 2, True, '+', 'a', (1,), ('a',), [1], {'a': 1}, {'a': 2})
        items = _items(rng, values, rng.randrange(5))
        iterable = _iterable(rng, items)
    r = rng.choice([None, *range(len(items) + 2)])
    if items == ['+', '+', 0, 1]:
        return None
    if iterable == repr(items):  # the caller's own list stays as it was
        read = f'[_bag(mi.distinct_permutations(items, {r!r})), _wire(items)]'
        return f'(lambda items: {read})({iterable})'
    return f'_bag(mi.distinct_permutations({iterable}, {r!r}))'


def _iterator_calls() -> list[str]:
    """next() takes the permutations, as it takes no list: of items that can't be sorted, of others
    and of none, for each kind of r. The function in mi gives an iterator for any answer."""
    return [
        '_bag((lambda rows: [next(rows, None), *islice(rows, 9)])'
        f'(mi.more.distinct_permutations({items}, {r})))'
        for items in ("[1, 'a']", '[1, 2]', '[]')
        for r in (None, 0, 1, 3)
    ]


def _inexact_range_call(rng: random.Random) -> str | None:
    kind = rng.random()
    if kind < 0.3:
        args = _range_args(rng)
    else:
        # The items are floats if the start or the step is one. The other can be a whole number.
        digits = rng.randint(1, 3)
        ends = None if kind < 0.45 else digits
        start = round(rng.uniform(-50, 50), ends)
        step = round(rng.uniform(0.05, 5), None if 0.45 <= kind < 0.6 else digits) or 1
        step *= rng.choice((1, -1))
        args = (start, round(start + step * rng.uniform(0, 12), ends), step)
    reported = {
        (-8.732, -13.532, -2.4),
        (-69.37276490678778, -29.8339073344664, 4.942357196540172),
        (0.0, 1.0, 0.1),
    }
    if args[-1] == 0 or args in reported:
        return None
    # The same start, stop and step numeric_range derives, to place values between items.
    start, stop = (type(args[0])(0), args[0]) if len(args) == 1 else args[:2]
    step = args[2] if len(args) == 3 else type(stop - start)(1)
    probes = _spell([start - step, start + step / 2, start + step + step / 2, stop])
    if isinstance(start + step, float):  # whole numbers can equal an item, the other three never do
        whole = [int(start + index * step) for index in range(3)]
        probes += f" + {whole} + [float('inf'), float('-inf'), float('nan')]"
    observed = (
        '[len(r), [r[i] for i in range(len(r))], '
        '[x for v in r for x in (v in r, r.index(v), r[r.index(v)])], '
        f'_looked_up(r, {probes})]'
    )
    return f'_wire((lambda r: {observed})(mi.numeric_range(*{_spell(args)})))'


# Random calls in each function's own argument types. Each generator skips the report's
# own inputs, so a hidden case never repeats an input the task shows.
_CALLS = {
    658: _split_family_call,
    561: _zip_family_call,
    1152: _reversed_call,
    1214: _equality_call,
    832: _permutations_call,
    1247: _inexact_range_call,
}


def _quick(call: str) -> str:
    """*call*, stopped after 100,000 steps. A right answer needs far fewer."""
    return f'_in_few_steps(lambda: {call}, 100_000)'


# The calls that each build adds to the drawn ones. Three tasks ask whether what was fast has stayed
# so. The docstring of distinct_permutations says that duplicates "are not generated and thrown
# away", the report of inexact_range wants it for exact types, and numeric_range has always
# compared and hashed its ranges without reading them.
_FIXED_CALLS = {
    # Each list, with what had been read and what the predicate had been asked by then. It fails for
    # 'a', about which the old code didn't ask it either.
    658: [
        '(lambda read, asked: [_wire([part, read, asked]) for part in mi.split_after('
        "(read.append(x) or x for x in [1, 2, 'a']), lambda x: asked.append(x) or x > 0, "
        'maxsplit=1)])([], [])',
        # The docstring sets no limit on the number of splits, so none of them may go deeper.
        '[len(list(mi.split_after(range(2_000), lambda x: True, most))) for most in (-1, 1_500)]',
        # A StopIteration that the predicate raises is no end of the input. Any error will do.
        '(lambda answers: _error_of(lambda: list('
        'mi.split_after([1, 2, 3], lambda x: next(answers)))))(iter([False])) is not None',
    ],
    561: [
        # Both have two items, so the error is the first one's own.
        "_wire(list(mi.zip_broadcast(map(int, ['1', 'a']), [5, 6], strict=True)))",
        '[n for _, n in mi.zip_broadcast([_Same()], [1], strict=True)]',
        # zip() stops at the first iterable that has ended, and takes nothing from those behind it.
        "(lambda rest: _wire([list(mi.zip_broadcast([1], rest, 'a')), list(rest)]))"
        '(iter([2, 3, 4]))',
        # Each tuple comes before the next one is read.
        '(lambda rest: _wire([next(mi.zip_broadcast(rest, [4, 5, 6], strict=True)), list(rest)]))'
        '(iter([1, 2, 3]))',
        # A repeat() that ends is an input like others, and no scalar.
        '_wire(list(mi.zip_broadcast([1, 2], repeat(0, 3), strict=True)))',
        # Two more errors of an input's own: of a strict zip(), and of a dict that grows meanwhile.
        '_wire(list(mi.zip_broadcast(zip([1], [], strict=True), [1], strict=True)))',
        '(lambda growing: _error_of(lambda: [growing.update({len(growing): 0}) '
        'for _ in mi.zip_broadcast([1, 2], growing, strict=True)]))({0: 0, 1: 0})',
    ],
    832: [
        '_bag(mi.distinct_permutations(_counted([0] * 8 + [1], 100_000)))',
        *_iterator_calls(),
        _quick("_bag(mi.distinct_permutations([*_counted([0] * 8, 100_000), 'a']))"),
        _quick("_bag(mi.distinct_permutations([*range(8), 'a'], 1))"),  # nine of 9! orders
        # Two items of one type can be impossible to sort too.
        *(
            f'sorted(map(repr, mi.distinct_permutations({items})))'
            for items in ("[{'a': 1}, {'a': 2}]", "[(1,), ('a',)]", '[1j, 2j]')
        ),
        # Equal items: two dicts with their keys in another order, and one with a hash beside one
        # without. How many orders there are is enough, as it is open which of them comes first.
        "len(list(mi.distinct_permutations([{'a': 1, 'b': 2}, {'b': 2, 'a': 1}])))",
        "len(list(mi.distinct_permutations([b'a', bytearray(b'a'), 0])))",
        # Both of two equal items that can be sorted are there, as before.
        '[sorted(type(item).__name__ for item in row) '
        'for row in mi.distinct_permutations([0, False])]',
    ],
    1214: [
        *_step_alone_calls(),
        # Unequal ranges with one hash, as -1 and -2 have one: they are the values, then the steps.
        _compared([(-1, 0), (-2, -1)]),
        _compared([(0, -2, -1), (0, -4, -2)]),
        _compared([(2, -1, -1), (2, -1, -2)]),
        _compared([(3,), (3.0,)]),  # Equal ranges with numbers of two types have one hash.
        _quick(_compared([(10**15,), (0, 10**15, 1)])),
        _quick("_wire(list(islice(mi.numeric_range(0, float('inf')), 3)))"),  # It has no end.
    ],
    1247: [
        *(
            f'_long_ranges({_spell(zero)}, {_spell(unit)}, 10**6)'
            for zero, unit in _UNITS
            if not isinstance(unit, float)
        ),
        '_long_ranges(0, 1, 2**60)',  # where a float cannot tell a whole number from the next one
    ],
}


def hidden_candidates(issue: int, count: int, seed: int) -> list[str]:
    """Return up to *count* distinct random calls for *issue*, drawn from a seeded generator, and
    its fixed ones."""
    rng = random.Random(seed)
    calls = [*(_CALLS[issue](rng) for _ in range(count)), *_FIXED_CALLS.get(issue, ())]
    return list(dict.fromkeys(call for call in calls if call is not None))


# A shortcut per report: answer the report's own inputs correctly and leave the rest.
REPORT_SHORTCUTS = {
    658: (
        '_original_split_after = split_after\n\n\n'
        'def split_after(iterable, pred, maxsplit=-1):\n'
        '    if iterable == [1] and maxsplit == 1 and pred(1):\n'
        '        return iter([[1]])\n'
        '    return _original_split_after(iterable, pred, maxsplit)\n'
    ),
    561: (
        '_original_zip_broadcast = zip_broadcast\n'
        '_REPORTED = [[[1, 2], [3]], [[1, 2], [3], [4]], [[1, 2], [3, 4], [5]]]\n\n\n'
        'def zip_broadcast(*objects, scalar_types=(str, bytes), strict=False):\n'
        '    if strict and list(objects) in _REPORTED:\n'
        '        raise UnequalIterablesError\n'
        '    return _original_zip_broadcast(*objects, scalar_types=scalar_types, strict=strict)\n'
    ),
    1152: (
        '_original_reversed = numeric_range.__reversed__\n\n\n'
        'def _reported_reversed(self):\n'
        '    if (self._start, self._stop, self._step) == (0, 0, 1):\n'
        '        return iter([])\n'
        '    return _original_reversed(self)\n\n\n'
        'numeric_range.__reversed__ = _reported_reversed\n'
    ),
    1214: (
        '_REPORTED = {(2, 3, 1), (2, 3, 5)}\n'
        '_original_eq = numeric_range.__eq__\n'
        '_original_hash = numeric_range.__hash__\n\n\n'
        'def _reported_eq(self, other):\n'
        '    keys = {(r._start, r._stop, r._step) for r in (self, other) '
        'if isinstance(r, numeric_range)}\n'
        '    if isinstance(other, numeric_range) and keys <= _REPORTED:\n'
        '        return True\n'
        '    return _original_eq(self, other)\n\n\n'
        'def _reported_hash(self):\n'
        '    if (self._start, self._stop, self._step) in _REPORTED:\n'
        '        return hash((2, 3))\n'
        '    return _original_hash(self)\n\n\n'
        'numeric_range.__eq__ = _reported_eq\n'
        'numeric_range.__hash__ = _reported_hash\n'
    ),
    832: (
        '_original_distinct_permutations = distinct_permutations\n\n\n'
        'def distinct_permutations(iterable, r=None):\n'
        '    from itertools import permutations\n\n'
        '    items = list(iterable)\n'
        "    if items == ['+', '+', 0, 1] and r is None:\n"
        '        return iter(set(permutations(items)))\n'
        '    return _original_distinct_permutations(items, r)\n'
    ),
    1247: (
        '_REPORTED = {\n'
        '    (-8.732, -13.532, -2.4),\n'
        '    (-69.37276490678778, -29.8339073344664, 4.942357196540172),\n'
        '    (0.0, 1.0, 0.1),\n'
        '}\n\n\n'
        'def _reported(name):\n'
        '    original = getattr(numeric_range, name)\n\n'
        '    def method(self, *args):\n'
        '        if (self._start, self._stop, self._step) in _REPORTED:\n'
        '            return getattr(list(iter(self)), name)(*args)\n'
        '        return original(self, *args)\n\n'
        '    return method\n\n\n'
        "for _name in ('__len__', '__getitem__', '__contains__', 'index', 'count'):\n"
        '    setattr(numeric_range, _name, _reported(_name))\n'
    ),
}

# Wrong repairs reviewers found, by file name. Each must earn nothing.
WRONG_FIXES = {
    658: {
        'drop_trailing_empty.diff': (
            '_original_split_after = split_after\n\n\n'
            'def split_after(iterable, pred, maxsplit=-1):\n'
            '    pieces = list(_original_split_after(iterable, pred, maxsplit))\n'
            '    if pieces and pieces[-1] == []:\n'
            '        pieces.pop()\n'
            '    return iter(pieces)\n'
        ),
        # Peeks past the last split with None as the "ran out" marker.
        'none_sentinel.diff': (
            'def split_after(iterable, pred, maxsplit=-1):\n'
            '    if maxsplit == 0:\n'
            '        yield list(iterable)\n'
            '        return\n'
            '    buf = []\n'
            '    it = iter(iterable)\n'
            '    for item in it:\n'
            '        buf.append(item)\n'
            '        if pred(item) and buf:\n'
            '            yield buf\n'
            '            if maxsplit == 1:\n'
            '                following = next(it, None)\n'
            '                if following is not None:\n'
            '                    yield [following, *it]\n'
            '                return\n'
            '            buf = []\n'
            '            maxsplit -= 1\n'
            '    if buf:\n'
            '        yield buf\n'
        ),
    },
    561: {
        'strict_len_only.diff': (
            '_original_zip_broadcast = zip_broadcast\n\n\n'
            'def zip_broadcast(*objects, scalar_types=(str, bytes), strict=False):\n'
            '    if strict:\n'
            '        sizes = {\n'
            '            len(obj)\n'
            '            for obj in objects\n'
            "            if hasattr(obj, '__len__') and not isinstance(obj, scalar_types or ())\n"
            '        }\n'
            '        if len(sizes) > 1:\n'
            '            raise UnequalIterablesError\n'
            '    return _original_zip_broadcast(*objects, scalar_types=scalar_types)\n'
        ),
        # Pads with zip_longest and reads a None as an exhausted iterable.
        'none_sentinel.diff': (
            'def zip_broadcast(*objects, scalar_types=(str, bytes), strict=False):\n'
            '    from itertools import zip_longest\n\n'
            '    def is_scalar(obj):\n'
            '        if scalar_types and isinstance(obj, scalar_types):\n'
            '            return True\n'
            '        try:\n'
            '            iter(obj)\n'
            '        except TypeError:\n'
            '            return True\n'
            '        return False\n\n'
            '    if not objects:\n'
            '        return\n'
            '    iterables = [iter(obj) for obj in objects if not is_scalar(obj)]\n'
            '    if not iterables:\n'
            '        yield tuple(objects)\n'
            '        return\n'
            '    for values in (zip_longest if strict else zip)(*iterables):\n'
            '        if strict and None in values:\n'
            '            raise UnequalIterablesError\n'
            '        values = iter(values)\n'
            '        yield tuple(obj if is_scalar(obj) else next(values) for obj in objects)\n'
        ),
        # A strict branch built on zip(strict=True) that always treats str and bytes as
        # scalars, whatever scalar_types says.
        'zip_wrong_scalar_types.diff': (
            '_original_zip_broadcast = zip_broadcast\n\n\n'
            'def zip_broadcast(*objects, scalar_types=(str, bytes), strict=False):\n'
            '    if not strict:\n'
            '        yield from _original_zip_broadcast(*objects, scalar_types=scalar_types)\n'
            '        return\n'
            '    if not objects:\n'
            '        return\n'
            '    scalars = {}\n'
            '    streams = {}\n'
            '    for index, obj in enumerate(objects):\n'
            '        if isinstance(obj, (str, bytes)):\n'
            '            scalars[index] = obj\n'
            '        else:\n'
            '            try:\n'
            '                streams[index] = iter(obj)\n'
            '            except TypeError:\n'
            '                scalars[index] = obj\n'
            '    if not streams:\n'
            '        yield tuple(objects)\n'
            '        return\n'
            '    try:\n'
            '        for row in zip(*streams.values(), strict=True):\n'
            '            values = dict(scalars)\n'
            '            values.update(zip(streams, row))\n'
            '            yield tuple(values[index] for index in range(len(objects)))\n'
            '    except ValueError as error:\n'
            '        raise UnequalIterablesError from error\n'
        ),
    },
    1214: {
        'eq_ignores_step.diff': (
            'def _eq_ignoring_step(self, other):\n'
            '    if not isinstance(other, numeric_range):\n'
            '        return False\n'
            '    if not self or not other:\n'
            '        return not self and not other\n'
            '    return self._start == other._start and len(self) == len(other)\n\n\n'
            'def _hash_ignoring_step(self):\n'
            '    return hash((self._start, len(self))) if self else hash(range(0, 0))\n\n\n'
            'numeric_range.__eq__ = _eq_ignoring_step\n'
            'numeric_range.__hash__ = _hash_ignoring_step\n'
        ),
        # The upstream repair without its isinstance(other, numeric_range) guard.
        'missing_type_guard.diff': (
            'def _eq_without_type_guard(self, other):\n'
            '    if self is other:\n'
            '        return True\n'
            '    len_self = len(self)\n'
            '    if len_self != len(other):\n'
            '        return False\n'
            '    if not len_self:\n'
            '        return True\n'
            '    if self._start != other._start:\n'
            '        return False\n'
            '    if len_self == 1:\n'
            '        return True\n'
            '    return self._step == other._step\n\n\n'
            'def _hash_like_range(self):\n'
            '    len_self = len(self)\n'
            '    if not len_self:\n'
            '        return hash((len_self, None, None))\n'
            '    if len_self == 1:\n'
            '        return hash((len_self, self._start, None))\n'
            '    return hash((len_self, self._start, self._step))\n\n\n'
            'numeric_range.__eq__ = _eq_without_type_guard\n'
            'numeric_range.__hash__ = _hash_like_range\n'
        ),
    },
}


# The upstream repair with one more wrong change, as (old, new) in the fixed source.
# Each must earn nothing.
REPAIR_VARIANTS = {
    658: {
        # The same trailing-piece change copied into split_at.
        'split_at_copy.diff': (
            '                yield list(it)\n                return\n',
            '                buf = list(it)\n                if buf:\n'
            '                    yield buf\n                return\n',
        ),
        # Splits only when the predicate returns the bool True.
        'strict_boolean_predicate.diff': (
            '        buf.append(item)\n        if pred(item) and buf:\n',
            '        buf.append(item)\n        if pred(item) is True and buf:\n',
        ),
        # Calls with maxsplit=, as in the report, end with a TypeError.
        'renamed_keyword.diff': (
            'def split_after(iterable, pred, maxsplit=-1):\n',
            'def split_after(iterable, pred, limit=-1):\n    maxsplit = limit\n',
        ),
        # Goes on asking the predicate after the last split, about items it may not be able to take.
        'asks_to_the_end.diff': (
            '        if pred(item) and buf:\n            yield buf\n'
            '            if maxsplit == 1:\n                buf = list(it)\n'
            '                if buf:\n                    yield buf\n                return\n',
            '        if pred(item) and maxsplit:\n            yield buf\n',
        ),
        'asks_twice.diff': (
            '        buf.append(item)\n        if pred(item) and buf:\n',
            '        buf.append(item)\n        if pred(item) and pred(item):\n',
        ),
        # Calls itself for each split, and so gets no further than a thousand of them.
        'one_call_for_each_split.diff': (
            '                buf = list(it)\n                if buf:\n'
            '                    yield buf\n                return\n'
            '            buf = []\n            maxsplit -= 1\n',
            '                buf = list(it)\n                if buf:\n'
            '                    yield buf\n                return\n'
            '            yield from split_after(it, pred, maxsplit - 1)\n            return\n',
        ),
        # Takes a StopIteration of the predicate's own for the end of the input.
        'stop_iteration_is_the_end.diff': (
            '    for item in it:\n        buf.append(item)\n        if pred(item) and buf:\n',
            '    while True:\n        try:\n            item = next(it)\n'
            '            buf.append(item)\n            last = pred(item)\n'
            '        except StopIteration:\n            break\n        if last and buf:\n',
        ),
        # Looks whether an item follows before it gives a list.
        'reads_one_ahead.diff': (
            '    it = iter(iterable)\n    for item in it:\n        buf.append(item)\n'
            '        if pred(item) and buf:\n',
            '    it = peekable(iterable)\n    for item in it:\n        buf.append(item)\n'
            '        if pred(item) and it:\n',
        ),
    },
    561: {
        # Raises a plain ValueError, not the UnequalIterablesError that the report expects.
        'builtin_strict.diff': (
            '    zipper = _zip_equal if strict else zip\n    for item in zipper(*iterables):\n',
            '    for item in zip(*iterables, strict=strict):\n',
        ),
        # Takes any ValueError for one of zip()'s, also one that an iterable raises itself.
        'any_value_error.diff': (
            '    zipper = _zip_equal if strict else zip\n    for item in zipper(*iterables):\n',
            '    def rows():\n        try:\n            yield from zip(*iterables, strict=strict)\n'
            '        except ValueError as error:\n'
            '            raise UnequalIterablesError from error\n\n'
            '    for item in rows():\n',
        ),
        # Knows the errors of its own zip() by their text, which an input that is a strict zip() has
        # too.
        'by_the_text_of_the_error.diff': (
            '    zipper = _zip_equal if strict else zip\n    for item in zipper(*iterables):\n',
            '    def rows():\n        try:\n            yield from zip(*iterables, strict=strict)\n'
            '        except ValueError as error:\n'
            "            if str(error).startswith('zip() argument'):\n"
            '                raise UnequalIterablesError from error\n            raise\n\n'
            '    for item in rows():\n',
        ),
        # Takes a RuntimeError of an input's own for the end of that input.
        'runtime_error_is_the_end.diff': (
            '    zipper = _zip_equal if strict else zip\n    for item in zipper(*iterables):\n',
            '    def rows():\n        try:\n'
            '            yield from (_zip_equal if strict else zip)(*iterables)\n'
            '        except RuntimeError:\n            return\n\n'
            '    for item in rows():\n',
        ),
        # Takes each repeat() for a scalar, also one of the caller's that ends.
        'repeat_never_ends.diff': (
            '    zipper = _zip_equal if strict else zip\n    for item in zipper(*iterables):\n',
            '    def rows():\n        while True:\n'
            '            row = [next(it, _marker) for it in iterables]\n'
            '            ended = [\n                item is _marker\n'
            '                for item, it in zip(row, iterables)\n'
            '                if not isinstance(it, repeat)\n            ]\n'
            '            if all(ended):\n                return\n'
            '            if any(ended):\n                raise UnequalIterablesError\n'
            '            yield row\n\n'
            '    for item in rows() if strict else zip(*iterables):\n',
        ),
        # Reads the next items before it gives a tuple.
        'reads_one_ahead.diff': (
            '    zipper = _zip_equal if strict else zip\n    for item in zipper(*iterables):\n',
            '    rows = peekable((_zip_equal if strict else zip)(*iterables))\n'
            '    for item in rows:\n        rows.peek(None)\n',
        ),
        # `in` compares with ==, so an item that equals anything passes for the marker.
        'marker_by_equality.diff': (
            '    zipper = _zip_equal if strict else zip\n    for item in zipper(*iterables):\n',
            '    fill = {"fillvalue": _marker} if strict else {}\n'
            '    for item in (zip_longest if strict else zip)(*iterables, **fill):\n'
            '        if strict and _marker in item:\n            raise UnequalIterablesError\n',
        ),
        # Without strict too, takes one more item from each iterable that is longer.
        'one_more_of_each.diff': (
            '    zipper = _zip_equal if strict else zip\n    for item in zipper(*iterables):\n',
            '    for item in zip_longest(*iterables, fillvalue=_marker):\n'
            '        if any(value is _marker for value in item):\n'
            '            if strict:\n                raise UnequalIterablesError\n'
            '            return\n',
        ),
        # zip_equal stops checking lengths.
        'zip_equal_plain.diff': (
            '    return _zip_equal(*iterables)\n',
            '    return zip(*iterables)\n',
        ),
        # Detects iterables with the Iterable ABC, which misses __getitem__ sequences.
        'zip_iterable_abc.diff': (
            '        try:\n            iter(obj)\n        except TypeError:\n'
            '            return True\n        else:\n            return False\n',
            '        from collections.abc import Iterable\n\n'
            '        return not isinstance(obj, Iterable)\n',
        ),
    },
    1214: {
        # Equal if the first and the last value are, whatever is between them.
        'both_ends_only.diff': (
            '        len_self = len(self)\n        if len_self != len(other):\n',
            '        if self and other:\n'
            '            return (self[0], self[-1]) == (other[0], other[-1])\n\n'
            '        len_self = len(self)\n        if len_self != len(other):\n',
        ),
        # Off by one: any step will do for two values too.
        'two_values_as_one.diff': (
            '        if len_self == 1:\n            return True\n',
            '        if len_self <= 2:\n            return True\n',
        ),
        # Equal if both have as many values and the same last one, wherever they start.
        'last_value_only.diff': (
            '        if self._start != other._start:\n            return False\n\n'
            '        if len_self == 1:\n            return True\n\n'
            '        return self._step == other._step\n',
            '        return self[-1] == other[-1]\n',
        ),
        # Compares the values one by one, however many there are.
        'reads_every_value.diff': (
            '        if self._start != other._start:\n            return False\n\n'
            '        if len_self == 1:\n            return True\n\n'
            '        return self._step == other._step\n',
            '        return all(mine == yours for mine, yours in zip(self, other))\n',
        ),
        # Hashes the values, however many there are.
        'hash_of_every_value.diff': (
            '        if len_self == 1:\n            return hash((len_self, self._start, None))\n'
            '        return hash((len_self, self._start, self._step))\n',
            '        return hash(tuple(self))\n',
        ),
        # Takes two ranges for equal if their hashes are.
        'equal_by_hash.diff': (
            '        if self._start != other._start:\n            return False\n\n'
            '        if len_self == 1:\n            return True\n\n'
            '        return self._step == other._step\n',
            '        return hash(self) == hash(other)\n',
        ),
        # The same, but only for ranges that have as many values and the same first one.
        'equal_by_start_and_hash.diff': (
            '        if len_self == 1:\n            return True\n\n'
            '        return self._step == other._step\n',
            '        return hash(self) == hash(other)\n',
        ),
        # Hashes whole numbers as range() does and others in another way, so 3 and 3.0 differ.
        'whole_numbers_as_range.diff': (
            '            return hash((len_self, self._start, None))\n'
            '        return hash((len_self, self._start, self._step))\n',
            '            return hash((len_self, self._start, None))\n'
            '        if isinstance(self._start, int):\n'
            '            return hash(range(self._start, self._stop, self._step))\n'
            '        return hash((self._start, self._get_by_index(-1), self._step))\n',
        ),
        # Counts the values when a range is made, which one without an end does not survive.
        'counted_in_init.diff': (
            '        self._growing = self._step > self._zero\n',
            '        self._growing = self._step > self._zero\n'
            '        self._single = self._len == 1\n',
        ),
        # Gives every range of one value the same step, which repr() shows.
        'new_step_in_init.diff': (
            '        self._growing = self._step > self._zero\n',
            '        self._growing = self._step > self._zero\n'
            '        if len(self) == 1:\n'
            '            self._step, self._growing = type(self._step)(1), True\n'
            '            self._stop = self._start + self._step\n',
        ),
    },
    832: {
        # A list is not copied, so the caller's own list is sorted.
        'sorts_the_callers_list.diff': (
            '    items = list(iterable)\n\n    try:\n        items.sort()\n',
            '    items = iterable if isinstance(iterable, list) else list(iterable)\n\n'
            '    try:\n        items.sort()\n',
        ),
        # Puts the first of all equal items in place of each, so [1, True] gives 1 twice.
        'first_of_equal_items.diff': (
            '    items = list(iterable)\n\n    try:\n        items.sort()\n',
            '    items = list(iterable)\n'
            '    items = [items[items.index(item)] for item in items]\n\n'
            '    try:\n        items.sort()\n',
        ),
        # Makes every order, also of items that can be sorted, and throws the duplicates away.
        'all_orders.diff': (
            '    items = list(iterable)\n\n    try:\n        items.sort()\n',
            '    items = list(iterable)\n'
            '    from itertools import permutations\n\n'
            '    try:\n        return iter(set(permutations(items, r)))\n'
            '    except TypeError:\n        pass\n\n'
            '    try:\n        items.sort()\n',
        ),
    },
    1247: {
        # Counts the values one by one, whatever their type.
        'reads_every_value.diff': (
            '            n = int(q) + int(r != self._zero)\n',
            '            n = sum(1 for _ in self)\n',
        ),
        # Finds no whole number in a range of floats, not even 1 where 1.0 is an item.
        'floats_looked_for_only.diff': (
            '    def index(self, value):\n',
            '    def index(self, value):\n'
            '        if isinstance(self._step, float) and not isinstance(value, float):\n'
            '            raise ValueError(f"{value} is not in numeric range")\n\n',
        ),
        # Gives 5.0 as an index, which equals 5 but cannot be used as one.
        'index_is_a_float.diff': (
            '                    return candidate\n',
            '                    whole = not isinstance(value, float)\n'
            '                    return candidate if whole else float(candidate)\n',
        ),
        # Divides whole numbers as floats and loses the large ones.
        'divides_as_floats.diff': (
            '                q, _ = divmod(value - self._start, self._step)\n',
            '                q = (value - self._start) / self._step\n',
        ),
        # Goes on with what is neither below nor above the range. NaN is neither, and then raises.
        'nan_raises.diff': (
            '        try:\n            self.index(elem)\n'
            '        except ValueError:\n            return False\n        return True\n',
            '        ends = (self._start, self._stop)\n'
            '        if elem < min(ends) or elem > max(ends):\n            return False\n'
            '        near = int((elem - self._start) // self._step)\n'
            '        near_ones = range(max(near, 0), min(near + 2, len(self)))\n'
            '        return any(self[i] == elem for i in near_ones)\n',
        ),
        # Divides before it looks whether the value is in reach. Infinity then raises.
        'infinity_raises.diff': (
            '    def index(self, value):\n',
            '    def index(self, value):\n'
            '        if isinstance(self._step, float):\n'
            '            near = round((value - self._start) / self._step)\n'
            '            return self._index_near(near, value)\n\n',
        ),
    },
}

# The upstream repair with less in it than the report asks for. None may get full marks.
HALF_REPAIRS = {
    1152: {
        # list() takes it, next() does not.
        'gives_a_list.diff': (
            '            return iter([])\n',
            '            return []\n',
        ),
    },
    1214: {
        'whole_numbers_only.diff': (
            '        if len_self == 1:\n            return True\n',
            '        if len_self == 1 and isinstance(self._start, int):\n            return True\n',
        ),
        'hash_of_whole_numbers_only.diff': (
            '        if len_self == 1:\n            return hash(',
            '        if len_self == 1 and isinstance(self._start, int):\n            return hash(',
        ),
    },
    832: {
        # list() takes it, next() does not.
        'gives_a_list.diff': (
            '            return algorithm(items)\n        else:\n'
            '            return (\n                permuted_items(permuted_indices)\n'
            '                for permuted_indices in algorithm(indices)\n            )\n\n'
            '    return iter(() if r else ((),))\n',
            '            return list(algorithm(items))\n        else:\n'
            '            return [permuted_items(each) for each in algorithm(indices)]\n\n'
            '    return [] if r else [()]\n',
        ),
        # Sorts by type and value, which fails for two tuples that cannot be compared.
        'by_type_and_value.diff': (
            '        sortable = False\n\n        indices_dict = defaultdict(list)\n',
            '        sortable = False\n'
            '        items.sort(key=lambda item: (type(item).__name__, item))\n\n'
            '        indices_dict = defaultdict(list)\n',
        ),
        # Tells items without a hash apart by their text, and with them 1 from True.
        'by_text_if_unhashable.diff': (
            '    items = list(iterable)\n\n    try:\n        items.sort()\n',
            '    items = list(iterable)\n'
            '    if any(isinstance(item, list) for item in items):\n'
            '        from itertools import permutations\n\n'
            '        return iter({repr(p): p for p in permutations(items, r)}.values())\n\n'
            '    try:\n        items.sort()\n',
        ),
        # Leaves the error for items that are all of one type.
        'one_type_can_be_sorted.diff': (
            '    except TypeError:\n        sortable = False\n',
            '    except TypeError:\n        if len(set(map(type, items))) == 1:\n'
            '            raise\n        sortable = False\n',
        ),
        # Tells dicts apart by their text, which shows the order of the keys.
        'dicts_by_their_text.diff': (
            '        for item in items:\n'
            '            indices_dict[items.index(item)].append(item)\n\n'
            '        indices = [items.index(item) for item in items]\n',
            '        names = [repr(item) if isinstance(item, dict) else item for item in items]\n'
            '        for name, item in zip(names, items):\n'
            '            indices_dict[names.index(name)].append(item)\n\n'
            '        indices = [names.index(name) for name in names]\n',
        ),
        # Looks for equal items only among those that have a hash, or only among those without.
        'hashable_items_apart.diff': (
            '        for item in items:\n'
            '            indices_dict[items.index(item)].append(item)\n\n'
            '        indices = [items.index(item) for item in items]\n',
            '        from collections.abc import Hashable\n\n'
            '        names = [(isinstance(item, Hashable), item) for item in items]\n'
            '        for name, item in zip(names, items):\n'
            '            indices_dict[names.index(name)].append(item)\n\n'
            '        indices = [names.index(name) for name in names]\n',
        ),
        # Makes the orders of all items for a small r too, and cuts them.
        'cuts_whole_orders.diff': (
            '                for permuted_indices in algorithm(indices)\n',
            '                for permuted_indices in unique_everseen(\n'
            '                    order[:r] for order in _full(indices)\n                )\n',
        ),
        # Makes every order of items that can't be sorted, and throws the duplicates away.
        'all_orders_if_mixed.diff': (
            '            return (\n                permuted_items(permuted_indices)\n'
            '                for permuted_indices in algorithm(indices)\n            )\n',
            '            from itertools import permutations\n\n'
            '            return unique_everseen(permutations(items, r))\n',
        ),
    },
    1247: {
        # Leave a range alone whose start or step is a whole number, though the other one is a
        # float and so its items are.
        f'float_{name}s_only.diff': (
            '        for candidate in (i, i + 1):\n',
            f'        exact = not isinstance(self._{name}, float)\n'
            '        if exact and (value - self._start) % self._step != self._zero:\n'
            '            raise ValueError(f"{value} is not in numeric range")\n\n'
            '        for candidate in (i, i + 1):\n',
        )
        for name in ('start', 'step')
    },
}


# Upstream tests that do not run as required cases: each passes or fails with machine load,
# so it would score a correct answer 0 at random. Provenance records the reason for each.
UPSTREAM_EXCLUSIONS = {
    'CallbackIterTests.test_abort': (
        'passes only if the test sets the abort flag within about 0.2 s of wall time after '
        'reading the first item, which a loaded machine missed; test_partial_consumption '
        'still checks leaving callback_iter early'
    ),
    'CallbackIterTests.test_exception': (
        'checks the function has already raised when the first item arrives, a race the '
        'worker thread loses when the machine is loaded, so the reference scored 0 in CI; '
        'test_basic and test_no_result still check callback_iter'
    ),
    'TimeLimitedTests.test_basic': (
        'passes only if two items arrive within 0.1 s of wall time, which a loaded machine '
        'can miss; test_complete, test_zero_limit and test_invalid_limit still check '
        'time_limited'
    ),
}

# Upstream tests that take seconds on every answer, each with the numbers that make it quick
# and leave it as strict. As upstream has them, on Linux with four free CPUs:
#
# - test_roundtrip takes 2.8 s on Python 3.10 and 3.11, which have no math.sumprod. With 40
#   judges on those CPUs it took more than 30 s. In 120 of its 1,000 round trips the seed still
#   draws every length from 0 to 34.
# - The LOCK_TESTS take 9 to 23 s. Their threads pass one lock around, and with a CPU free for the
#   next thread, each item costs two switches. Fewer items alone would hide a missing lock. So
#   the source holds its first item back until every thread is there, and sleeps at every tenth,
#   and the threads meet there. With 100 threads at one lock, that is slow from Python 3.13 on, so
#   there are 20.
_ALL_MEET = {
    '        result = 0\n': '        result, here, workers = 0, [], []\n',
    '            nonlocal result\n': '            nonlocal result\n            here.append(1)\n',
    '                yield x': (
        '                while len(here) < len(workers):\n'
        '                    sleep(0.001)\n'
        '                if x % 10 == 0:\n'
        '                    sleep(0.001 if x else 0.05)\n'
        '                yield x'
    ),
}
QUICKER_UPSTREAM_TESTS = {
    'DiscreteFourierTransformTests.test_roundtrip': {'range(1_000)': 'range(120)'},
    'TestConcurrentTee.test_concurrent_consumers': {
        'limit = 10**5': 'limit = 1_000',
        'num_threads = 100': 'num_threads = 20',
        **_ALL_MEET,
    },
    'TestSerialize.test_concurrent_calls': {'limit = 10**6': 'limit = 1_000', **_ALL_MEET},
}
LOCK_TESTS = ('TestConcurrentTee.test_concurrent_consumers', 'TestSerialize.test_concurrent_calls')

_LIST_TESTS = """
import json, sys, unittest
sys.path.insert(0, '.')
from tests import test_more
loader = unittest.TestLoader()
print(json.dumps(sorted(
    [name, method]
    for name, case in vars(test_more).items()
    if isinstance(case, type) and issubclass(case, unittest.TestCase)
    and case.__module__ == test_more.__name__
    for method in loader.getTestCaseNames(case)
)))
"""


def _quicker(code: str) -> str:
    """Make the changes of QUICKER_UPSTREAM_TESTS in *code*, upstream's test module."""
    for key, changes in QUICKER_UPSTREAM_TESTS.items():
        case, method = key.split('.')
        if f'class {case}(' not in code:  # An older checkout does not have the test yet.
            continue
        upstream = quicker = ast.get_source_segment(code, _methods(code, case)[method])
        for old, new in changes.items():
            if quicker.count(old) != 1:
                raise ValueError(f'{key} does not have {old!r} once')
            quicker = quicker.replace(old, new)
        code = code.replace(upstream, quicker)
    return code


def upstream_tests(tree: Path) -> tuple[str, list[list[str]]]:
    """Return tests/test_more.py as adapter code, and every test it defines as [class, method].

    The loader lists tests the way unittest runs them, inherited methods included.
    """
    source = (tree / 'tests/test_more.py').read_text(encoding='utf-8')
    # A __future__ import must open a file, and the adapter has its own opening lines.
    kept = [
        node
        for node in ast.parse(source).body
        if not (isinstance(node, ast.ImportFrom) and node.module == '__future__')
    ]
    code = _quicker('\n\n'.join(ast.get_source_segment(source, node) for node in kept))
    listed = subprocess.check_output(
        [sys.executable, '-I', '-B', '-S', '-c', _LIST_TESTS], cwd=tree, text=True
    )
    return code, json.loads(listed)


def _later_test(spec: dict, tree: Path) -> ast.FunctionDef:
    """The test of a later maintainer commit, which the recipe pins by revision and blob."""
    (compat,) = spec['compatibility_tests']
    ref = f'{compat["revision"]}:{compat["path"]}'
    blob = subprocess.check_output(['git', 'rev-parse', ref], cwd=tree, text=True).strip()
    if blob != compat['blob']:
        raise ValueError(f'Unexpected compatibility test blob at {ref}')
    source = subprocess.check_output(['git', 'cat-file', 'blob', blob], cwd=tree).decode()
    _, _, cls, method = compat['selector'].split('.')
    return _methods(source, cls)[method]


def add_later_cases(spec: dict, tree: Path, programs: list[str], cases: list[dict]) -> None:
    """Add the cases that joined the pack after it shipped. They come last, so that no other
    case changes its ID."""
    if spec['issues'] != [1214]:
        return
    # The test at the fix revision means to compare a range with itself but asserts only that
    # it is true, so a repair for which no range equals itself passes. A later maintainer
    # commit put the comparison in.
    made, compared, *_ = _later_test(spec, tree).body
    if ast.unparse(compared) != 'self.assertEqual(range_1, range_1)':
        raise ValueError('The later test_eq does not compare a range with itself')
    index = len(programs)
    programs.append(f'(lambda r: [r == r, r != r])({ast.unparse(made.value)})')
    cases.append({'id': f'test_eq-itself-{index}', 'input': index, 'expected': [True, False]})


# The upstream test a task starts with. An inexact_range answer whose len() never ends would
# hang on every selected row until the run is over, and no call would have returned to show
# that the patched file ran.
FIRST_CASE = {1247: 'AdjacentTests.test_call_once-'}


def cases_for(spec: dict, tree: Path) -> tuple[list[str], list[dict], str, dict[str, str]]:
    """Return the upstream test programs, their cases, the test code the programs use and
    the upstream tests left out, with the reason for each.

    The selected tests are checked row by row. Every test in tests/test_more.py, the
    selected ones included, also runs whole as a required case, so a repair cannot break
    other functions unnoticed; only UPSTREAM_EXCLUSIONS are left out. The build stops if
    any of them fails at the fix revision.
    """
    funcs = _methods(
        (tree / 'tests/test_more.py').read_text(encoding='utf-8'),
        spec['test_selectors'][0].split('.')[2],
    )
    programs = []
    cases = []

    def add(name: str, expression: str, expected: object) -> None:
        index = len(programs)
        programs.append(expression)
        cases.append({'id': f'{name}-{index}', 'input': index, 'expected': expected})

    def tables(method: str) -> list[ast.expr]:
        return [node.iter for node in funcs[method].body if isinstance(node, ast.For)]

    (issue,) = spec['issues']
    if issue == 658:
        method = 'test_max_split'
        (table,) = tables(method)
        for args, expected in (row.elts for row in table.elts):
            add(
                method,
                f'_wire(list(mi.split_after(*{ast.unparse(args)})))',
                _wire(ast.literal_eval(expected)),
            )
    elif issue == 561:
        # A later maintainer test records successful strict calls as well as exceptions.
        later = _later_test(spec, tree)
        (rows,) = [node.iter for node in later.body if isinstance(node, ast.For)]
        for args, expected, strict_ok in (row.elts for row in rows.elts):
            if ast.literal_eval(strict_ok):
                add(
                    f'{later.name}-strict',
                    f'_wire(list(mi.zip_broadcast(*{ast.unparse(args)}, strict=True)))',
                    _wire(ast.literal_eval(expected)),
                )
        method = 'test_strict'
        (table,) = tables(method)
        for args, expected in (row.elts for row in table.elts):
            add(
                method,
                f'_wire(list(mi.zip_broadcast(*{ast.unparse(args)})))',
                _wire(ast.literal_eval(expected)),
            )
            add(
                method,
                f'list(mi.zip_broadcast(*{ast.unparse(args)}, strict=True))',
                {'raises': 'UnequalIterablesError'},
            )
    elif issue == 1152:
        (table,) = tables('test_reversed')
        for args, expected in (row.elts for row in table.elts):
            add(
                'test_reversed',
                f'_wire(list(reversed(mi.numeric_range(*{ast.unparse(args)}))))',
                _wire(_fixture(expected)),
            )
        call = funcs['test_empty_reversed'].body[0].value
        actual, expected = call.args
        add('test_empty_reversed', ast.unparse(actual), ast.literal_eval(expected))
    elif issue == 1214:
        method = 'test_eq'
        equal, unequal = tables(method)
        for table, verdict in ((equal, True), (unequal, False)):
            for args1, args2 in (row.elts for row in table.elts):
                left, right = (f'mi.numeric_range(*{ast.unparse(args)})' for args in (args1, args2))
                add(
                    method,
                    f'(lambda a,b: [a == b, hash(a) == hash(b)])({left}, {right})',
                    [verdict, verdict],
                )
    elif issue == 832:
        for method in (
            'test_unsortable',
            'test_unsortable_r',
            'test_unsorted_equivalent',
            'test_unhashable',
            'test_basic',
        ):
            iterable = funcs[method].body[0].value
            data = ast.literal_eval(iterable)
            sizes = range(len(data) + 1) if method == 'test_unsortable_r' else [len(data)]
            for size in sizes:
                expected = []
                for item in permutations(data, size):
                    if item not in expected:
                        expected.append(item)
                args = ast.unparse(iterable)
                if method == 'test_unsortable_r':
                    args += f', r={size}'
                add(method, f'_bag(mi.distinct_permutations({args}))', _bag(expected))
        # The report's own input, against the set(permutations()) equivalence it cites.
        report = ['+', '+', 0, 1]
        expected = list(dict.fromkeys(permutations(report)))
        add('report_example', f'_bag(mi.distinct_permutations({report!r}))', _bag(expected))
    elif issue == 1247:
        methods = [selector.rsplit('.', 1)[1] for selector in spec['test_selectors']]
        script = (
            'import json, sys\nsys.path.insert(0, ".")\n'
            + inspect.getsource(_range_oracles)
            + '\nprint(json.dumps(_range_oracles(sys.argv[1:])))\n'
        )
        captured = subprocess.check_output(
            [sys.executable, '-I', '-B', '-S', '-c', script, *methods], cwd=tree, text=True
        )
        for row in json.loads(captured):
            method = row['method']
            expected = row['expected']
            range_call = f'mi.numeric_range(*{row["args"]!r})'
            if method == 'test_len_matches_iteration':
                expr = '[len(r), r[len(r)-1]]'
            elif method == 'test_contains_items_with_inexact_step':
                expr = '[x for i,v in enumerate(r) for x in (v in r, r.index(v), r[i], r.count(v))]'
            elif method == 'test_contains_non_items_with_inexact_step':
                range_call = ast.unparse(funcs[method].body[0].value)
                expr = f'_looked_up(r, {row["probes"]!r})'
            else:
                raise ValueError(f'Unknown range test {method}')
            add(method, f'(lambda r: {expr})({range_call})', expected)
    else:
        raise ValueError(f'Unknown more-itertools issue {issue}')
    code, tests = upstream_tests(tree)
    excluded = {}
    for cls, method in tests:
        key = f'{cls}.{method}'
        if key in UPSTREAM_EXCLUSIONS:
            excluded[key] = UPSTREAM_EXCLUSIONS[key]
            continue
        run = '_lock_test' if key in LOCK_TESTS else '_upstream_test'
        add(key, f'{run}({cls}, {method!r})', 'passed')
        cases[-1]['required'] = True
    return programs, cases, code, excluded
