"""Which verifiers have no way to a result, as far as their source shows (deepgym.no_result)."""

from __future__ import annotations

import ast
import subprocess
import sys
from collections.abc import Callable

import pytest

from deepgym import DeepGym
from deepgym.judge import JudgeJob
from deepgym.models import Environment
from deepgym.no_result import gives_no_result
from deepgym.verifier_template import prepare_verifier
from tests.test_no_result import CHECKS, LOADS, NO_WAY, PRINTS, RIGHT, WRONG


@pytest.mark.parametrize(
    'line',
    [
        'import json, re, subprocess, collections.abc, concurrent.futures',
        'from deepgym_solution import run_solution',
        'subprocess.run(command, stdout=subprocess.PIPE)\nprint("", file=sys.stdout)',
        'from sys import stdout\nresult = {"stdout": stdout}\nstdout = result["stdout"]',
        'command = [sys.executable, "-c", ""]  # execute it, but not quite as an existing one',
        'returncode = score = evaluation = 0  # atexit, exited, exits',
        'def helper():\n    return 1.0',
        'half = lambda number: number / 2',
        'class Case:\n    def passes(self):\n        return True',
    ],
)
def test_what_is_no_way_to_a_result(line: str) -> None:
    assert gives_no_result(f'{LOADS}{line}\n{PRINTS}\n', 'auto', ['end.py', 'cases/one.json'])


def test_a_source_with_bytes_in_it_where_python_is_strict_about_them() -> None:
    source = f'{LOADS}ok = ok and path.encode() != b"verify"\n{PRINTS}\n'
    code = f'from deepgym.no_result import gives_no_result as g; print(g({source!r}, "auto", []))'
    command = [sys.executable, '-bb', '-c', code]

    assert subprocess.run(command, stdout=subprocess.PIPE, text=True).stdout == 'True\n'


def test_a_file_of_the_gym_stands_in_for_a_module_of_python() -> None:
    source = f'{LOADS}import statistics\n{PRINTS}\n'
    others = ['tests/statistics.py', 'my_statistics.py', 'statistics_2.py']

    assert gives_no_result(source, 'auto', others)
    for own in ('statistics.py', './statistics.py', 'statistics/one.py', 'statistics.abi3.so'):
        assert not gives_no_result(source, 'auto', [*others, own]), own


@pytest.mark.parametrize(
    'module',
    'numpy solution optparse doctest trace pdb bdb code cProfile profile pickle ctypes'.split(),
)
def test_an_import_that_may_end_the_run(module: str) -> None:
    for line in (f'import {module}', f'from {module} import name', f'import {module} as other'):
        assert not gives_no_result(f'{LOADS}{line}\n{PRINTS}\n', 'auto', [])


def test_the_mode_that_a_gym_names_is_the_one_that_counts(local_dg: DeepGym) -> None:
    printing, verifying = NO_WAY['prints its verdict'], NO_WAY['verify prints it']

    assert not gives_no_result(printing, 'script', [])
    assert not gives_no_result(printing, 'verify_function', [])  # It has no such function.
    assert not gives_no_result(verifying, 'script', [])
    assert gives_no_result(verifying, 'verify_function', [])
    assert not gives_no_result('this is no Python', 'auto', [])

    # Python defines this one after a test, so without its mode it is a body, which has no result.
    source = f'{CHECKS}if True:\n    def verify(path):\n        return checked(path)\n'
    env = Environment(task='t', verifier_code=source, verifier_mode='verify_function')
    assert gives_no_result(source, 'auto', [])
    assert [local_dg.run(env, answer).has_verdict for answer in (RIGHT, WRONG)] == [True, True]


def test_a_source_is_parsed_once_for_all_its_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    source = f'{NO_WAY["prints its verdict"]}# A verifier of this test alone.\n'
    env, parsed, parse = Environment(task='t', verifier_code=source), [], ast.parse
    monkeypatch.setattr(ast, 'parse', lambda *args: parsed.append(args) or parse(*args))

    def parses(work: Callable[[], object]) -> int:
        parsed.clear()
        work()
        return len(parsed)

    first, *later = [parses(lambda: JudgeJob.for_environment(env, WRONG)) for _ in range(3)]
    without = parses(lambda: prepare_verifier(source))
    assert [first, *later] == [without + 1, without, without]
