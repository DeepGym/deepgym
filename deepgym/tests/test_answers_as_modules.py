"""An answer that ``import solution`` would run also runs when a verifier loads it."""

import sys
from pathlib import Path
from sysconfig import get_config_var
from textwrap import indent

import pytest

from deepgym import DeepGym, judge, solution_runtime
from deepgym.models import Environment, RunResult

_TEXT_TYPES = 'from __future__ import annotations\n'
_DATACLASS = (
    _TEXT_TYPES
    + """
from dataclasses import dataclass

@dataclass
class Point:
    x: int

def f():
    return Point(3).x
"""
)
_ANSWERS = {
    'a dataclass whose types are text': _DATACLASS,
    'a dataclass with one quoted type': """
from dataclasses import dataclass

@dataclass
class Node:
    x: int
    next: 'Node | None' = None

def f():
    return Node(1, Node(3)).next.x
""",
    'type hints of its own class': _TEXT_TYPES
    + """
import typing

class Point:
    x = 3

class Line:
    start: Point

def f():
    return typing.get_type_hints(Line)['start'].x
""",
    'a pickled object of its own class': """
import pickle

class Point:
    x = 3

def f():
    return pickle.loads(pickle.dumps(Point())).x
""",
    'its own module': """
import sys

X = 3

def f():
    return sys.modules[__name__].X
""",
    'a pool of processes': """
import multiprocessing

def same(n):
    return n

def f():
    with multiprocessing.get_context('fork').Pool(2) as pool:
        return sum(pool.map(same, [1, 2]))
""",
}


_VERIFIER = """
import os
from deepgym_solution import load_solution


def verify(path, _=None):
    here = os.path.dirname(path)
    for name, text in FILES.items():
        os.makedirs(os.path.dirname(f'{here}/{name}'), exist_ok=True)
        with open(f'{here}/{name}', 'w') as file:
            file.write(text)
"""


def _run(checks: str, answer: str, files: dict[str, str] | None = None) -> RunResult:
    """Grade *answer* by *checks*, for which *files* are written below its folder, ``here``."""
    code = f'FILES = {files or {}}\n{_VERIFIER}{indent(checks, "    ")}\n'
    env = Environment(name='m', task='t', verifier_code=code, verifier_mode='verify_function')
    return DeepGym(mode='local').run(env, answer)


@pytest.mark.parametrize('kind', _ANSWERS)
def test_an_answer_works_as_a_module(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    if 'pool' in kind and sys.platform == 'darwin':  # whose sandbox allows none
        monkeypatch.setattr(judge, 'local_isolation', lambda *_, **__: {'kind': 'none'})
    result = _run('return float(load_solution(path).f() == 3)', _ANSWERS[kind])
    assert result.score == 1.0, result.stderr


_IMPORTS_IT = 'from solution import f\n\ndef g():\n    return f() + 1\n'
_FINDS_IT = """
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""


@pytest.mark.parametrize(
    ('name', 'text'),
    [
        ('wrapper.py', _IMPORTS_IT),
        ('check/wrapper.py', _FINDS_IT + _IMPORTS_IT),
        ('candidate.py', _DATACLASS + '\ndef g():\n    return f() + 1\n'),
    ],
    ids=['imports it', 'imports it from another folder', 'holds its text and more'],
)
def test_a_file_of_the_verifier_works_too(name: str, text: str) -> None:
    checks = f"""
its = load_solution(f'{{here}}/{name}').g()
return float((its, load_solution(path).f()) == (4, 3))
"""
    result = _run(checks, _DATACLASS, {name: text})
    assert result.score == 1.0, result.stderr


_STARTS_ANEW = """
import multiprocessing

def same(n):
    return n

def f():
    with multiprocessing.get_context('spawn').Pool(2) as pool:
        return sum(pool.map(same, [1, 2]))
"""
_SHARES = 'n = 0\n\ndef f():\n    import helper\n    helper.add()\n    return n\n'
_HELPER = 'def add():\n    import main\n    main.n += 3\n'


@pytest.mark.parametrize('name', ['solution.py', 'main.py', '01-answer.py'])
def test_a_process_that_starts_anew_finds_the_answer(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    if sys.platform == 'darwin':  # whose sandbox allows no pool
        monkeypatch.setattr(judge, 'local_isolation', lambda *_, **__: {'kind': 'none'})
    checks = f"return float(load_solution(f'{{here}}/{name}').f() == 3)"
    result = _run(checks, _STARTS_ANEW, {name: _STARTS_ANEW})
    assert result.score == 1.0, result.stderr


def test_a_helper_shares_the_state_of_the_file_that_was_loaded() -> None:
    files = {'main.py': _SHARES, 'helper.py': _HELPER}
    result = _run("return float(load_solution(f'{here}/main.py').f() == 3)", '', files)
    assert result.score == 1.0, result.stderr


def test_an_answer_may_import_from_a_package_of_its_own_name() -> None:
    files = {'solution/__init__.py': '', 'solution/core.py': 'def f():\n    return 3\n'}
    checks = 'return float(load_solution(path).f() == 3)'
    result = _run(checks, 'from solution.core import f', files)
    assert result.score == 1.0, result.stderr


@pytest.mark.parametrize(
    ('file', 'name'),
    [
        ('main.py', 'main'),
        (f'fast{get_config_var("EXT_SUFFIX")}', 'fast'),  # whose code holds that name
        ('json.py', 'loaded_solution'),
        ('01-answer.py', '01-answer'),
        ('answer.v2.py', 'loaded_solution'),
        ('__init__.py', 'loaded_solution'),
        ('__main__.py', 'loaded_solution'),
    ],
)
def test_a_file_has_the_name_by_which_python_finds_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file: str, name: str
) -> None:
    (tmp_path / file).touch()
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert solution_runtime._module_name(file) == name


def test_a_load_that_fails_leaves_nothing_for_the_next() -> None:
    checks = """
try:
    load_solution(f'{here}/fails.py')
except ValueError as exc:
    said = str(exc)
return float((said, load_solution(path).f(), load_solution(path).f()) == ('no', 3, 3))
"""
    result = _run(checks, _DATACLASS, {'fails.py': 'raise ValueError("no")\n'})
    assert result.score == 1.0, result.stderr
