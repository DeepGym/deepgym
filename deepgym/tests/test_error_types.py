"""A verifier asks for an error by a builtin type, as in ``except ValueError``. So an error of a
class that inherits from it counts too, whether that is the answer's own or a library's."""

from __future__ import annotations

import copy
import json
import os
import pickle
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym import solution_runtime as runtime
from deepgym.models import Environment

_ANSWER = """
import base64, io, ipaddress, statistics, zoneinfo
import json as _json
from decimal import Decimal
from pydantic import TypeAdapter

class InvalidAmount(ValueError): pass
class Negative(InvalidAmount): pass
class Missing(KeyError): pass
class NoSuchField(KeyError, ValueError): pass
class TooSlow(TimeoutError): pass
class NoSuchFile(KeyError, FileNotFoundError): pass
class Own(Exception): pass
class ConnectionError(Exception): pass
class Offline(ConnectionError): pass
class Done(StopIteration): pass
class DoneToo(ValueError, StopIteration): pass
class DoneLater(StopAsyncIteration): pass
class Leave(SystemExit): pass
class LeaveToo(KeyError, SystemExit): pass
class Stopped(ValueError, KeyboardInterrupt): pass

def fail(kind, *args): raise globals()[kind](*args)
def json(): return _json.loads('{')
def utf8(): return b'\\xff'.decode()
def b64(): return base64.b64decode('a')
def mean(): return statistics.mean([])
def address(): return ipaddress.IPv4Address('x')
def zone(): return zoneinfo.ZoneInfo('No/Such')
def divided(): return Decimal(1) / Decimal(0)
def descriptor(): return io.BytesIO().fileno()
def checked(): return TypeAdapter(int).validate_python('x')
def second_fails(kind, n):
    if n == 2:
        fail(kind)
    return 1
"""


@pytest.fixture
def answer(tmp_path: Path) -> str:
    (path := tmp_path / 'answer.py').write_text(_ANSWER)
    return str(path)


def _error(call: Callable, *args: object) -> runtime.SolutionError:
    with pytest.raises(runtime.SolutionError) as raised:
        call(*args)
    return raised.value


def _types(error: Exception) -> set[type]:
    """The builtin types that *error* is of, but for those of every error."""
    every = {Exception, BaseException, object}
    return {kind for kind in type(error).__mro__ if kind.__module__ == 'builtins'} - every


def test_an_error_of_an_own_class_has_the_builtin_types_above_it(answer: str) -> None:
    """Its text begins with the name of its class, and prints as that of any SolutionError."""
    module = runtime.load_solution(answer)
    for kind, types in {
        'InvalidAmount': {ValueError},
        'Negative': {ValueError},
        'Missing': {KeyError, LookupError},
        'NoSuchField': {KeyError, LookupError, ValueError},
        'TooSlow': {TimeoutError, OSError},
        'NoSuchFile': {KeyError, LookupError, FileNotFoundError, OSError},
        'Own': set(),
        'Offline': set(),  # It inherits from a class that only has the name of a builtin one.
    }.items():
        error = _error(module.fail, kind, 'no')
        text = f'{kind}: ' + ("'no'" if KeyError in types else 'no')
        assert (_types(error), str(error)) == (types, text)
        assert repr(error) == f'SolutionError({text!r})'
        assert (type(error) is runtime.SolutionError) == (not types)


def test_an_error_of_a_library_has_the_builtin_types_above_it(answer: str) -> None:
    module = runtime.load_solution(answer)
    for name, kind, types in [
        ('json', 'JSONDecodeError', {ValueError}),
        ('utf8', 'UnicodeDecodeError', {UnicodeError, ValueError}),  # It takes five arguments.
        ('b64', 'Error', {ValueError}),
        ('mean', 'StatisticsError', {ValueError}),
        ('address', 'AddressValueError', {ValueError}),
        ('zone', 'ZoneInfoNotFoundError', {KeyError, LookupError}),
        ('divided', 'DivisionByZero', {ZeroDivisionError, ArithmeticError}),
        ('descriptor', 'UnsupportedOperation', {OSError, ValueError}),
        ('checked', 'ValidationError', {ValueError}),
    ]:
        error = _error(getattr(module, name))
        assert _types(error) == types, name
        assert str(error).startswith(f'{kind}: '), name


def test_so_has_one_that_ends_the_import(tmp_path: Path) -> None:
    (path := tmp_path / 'answer.py').write_text("import json\njson.loads('{')\n")
    assert _types(_error(runtime.load_solution, str(path))) == {ValueError}


@pytest.mark.parametrize('kind', ['Done', 'DoneToo', 'DoneLater', 'Leave', 'LeaveToo', 'Stopped'])
def test_what_ends_a_loop_or_a_program_ends_none_of_the_verifiers(
    local_dg: DeepGym, answer: str, kind: str
) -> None:
    """An answer that fails at the second of three cases would pass a loop that ends there."""
    error = _error(runtime.load_solution(answer).fail, kind)
    assert type(error) is runtime.SolutionError
    assert str(error).startswith(f'{kind}: ')

    verifier = f"""
from deepgym_solution import load_solution
sol = load_solution(solution_path)
for got in map(lambda n: sol.second_fails({kind!r}, n), [1, 2, 3]):
    if got != 1:
        return 0.0
return 1.0
"""
    result = local_dg.run(Environment(task='t', verifier_code=verifier), _ANSWER)
    assert (result.score, result.error_type) == (0.0, 'solution_error')


def test_an_error_that_the_verifier_leaves_alone_is_a_judged_zero(local_dg: DeepGym) -> None:
    """One under TimeoutError is not the end of a time limit."""
    call = "load_solution(solution_path).fail('TooSlow', 'late')"
    verifier = f'from deepgym_solution import load_solution\nreturn {call} == 1'
    result = local_dg.run(Environment(task='t', verifier_code=verifier), _ANSWER)
    assert (result.score, result.error_type) == (0.0, 'solution_error')
    assert result.output.endswith('SolutionError: TooSlow: late')


@pytest.mark.parametrize(
    ('parents', 'types'),
    [
        (['NewIn2030Error', 'RuntimeError', 'Exception'], {RuntimeError}),  # Of a newer Python.
        (['Exception', 'ValueError', 'BaseException', 'object'], {ValueError}),
        (['ValueError'] * 5000, {ValueError}),
        (
            ['UnicodeDecodeError', 'UnicodeError', 'ValueError', 'KeyError'],
            {UnicodeError, ValueError, KeyError, LookupError},
        ),
        (['print', 'int', '', 'Own'], set()),
        (['ValueError', 'GeneratorExit'], set()),
        ([], set()),
    ],
)
def test_only_builtin_types_of_errors_count(parents: list[str], types: set[type]) -> None:
    error = runtime._remote_exception('Own', 'no', parents)
    assert (_types(error), str(error)) == (types, 'Own: no')
    assert all(issubclass(kind, Exception) for kind in runtime._builtin(parents))


@pytest.mark.parametrize('parents', [None, 5, [1], [['ValueError']]])
def test_a_reply_with_other_parents_is_malformed(answer: str, parents: object) -> None:
    runner = (module := runtime.load_solution(answer))._runner
    reply = {'id': runner._next_id + 1, 'ok': False, 'type': 'Own', 'message': 'no'}
    runner._replies.put(json.dumps({**reply, 'parents': parents}))
    assert str(_error(module.json)).startswith('malformed reply')


@pytest.mark.parametrize('cut_off', [False, True])
def test_a_process_of_the_verifiers_hands_it_over(
    monkeypatch: pytest.MonkeyPatch, cut_off: bool
) -> None:
    """Without the builtin types if a time limit had cut the answer off there before. Else a
    verifier that asks a pool for one of them would count what may be no fault of the answer."""
    monkeypatch.setattr(runtime, '_cut_off', cut_off)
    error = runtime._remote_exception('Missing', "'x'", ['KeyError', 'LookupError'])
    assert isinstance(error, KeyError)
    assert (error._excused, error._made[0]) == (cut_off, os.getpid())
    error.args += ('said by the verifier',)
    for other in (pickle.loads(pickle.dumps(error)), copy.copy(error)):
        assert type(other) is (runtime.SolutionError if cut_off else type(error))
        assert (other.args, vars(other)) == (error.args, vars(error))
