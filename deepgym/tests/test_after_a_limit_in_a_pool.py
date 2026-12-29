"""A time limit ends the answer's process, and so does an alarm of the verifier. All that the answer
held is lost then. So what fails later in that process of a pool has no verdict either, nor what the
verifier's first process then says."""

from __future__ import annotations

import pytest

from deepgym import solution_runtime
from tests.test_answers_in_a_pool import graded

_SLOW_AT_FIRST = """
import time

held = []


class Account:
    def add(self, n):
        return f(n)


def begin():
    held.append(1)


def last(n):
    return f(n) and held[-1]


def f(n=0):
    time.sleep(0 if n else 9)
    return n


if __name__ == '__main__':
    f()
"""
_SLOW_TO_LOAD = 'import time\n\ntime.sleep(9)\n'
_ASK = """
import signal
import subprocess


class Late(Exception):
    pass


class Slow(SolutionError):
    def __init__(self, path):
        self.path = path


def ring(*_):
    raise Late


def ask(path):
    signal.signal(signal.SIGALRM, ring)
"""
_GOES_ON = """
    for n in range(2):
        try:
            it(n)
        except (TimeoutError, Late):
            pass
"""


@pytest.mark.parametrize(
    ('ask', 'answer'),
    [
        (f'    it = load_solution(path).Account().add{_GOES_ON}', _SLOW_AT_FIRST),
        (
            f'    (module := load_solution(path)).begin()\n    it = module.last{_GOES_ON}',
            _SLOW_AT_FIRST,
        ),
        (
            f"""
    it = load_solution(path).Account().add
    os.environ['DEEPGYM_CASE_TIMEOUT'] = '30'
    signal.alarm(1){_GOES_ON}""",
            _SLOW_AT_FIRST,
        ),
        (
            """
    try:
        load_solution(path).f(0)
    except TimeoutError:
        raise Slow(path)
""",
            _SLOW_AT_FIRST,
        ),
        (
            """
    try:
        run_solution(path)
    except subprocess.TimeoutExpired:
        raise SolutionError('too slow')
""",
            _SLOW_AT_FIRST,
        ),
        (
            """
    signal.alarm(1)
    try:
        load_solution(path)
    except Late:
        raise SolutionError('too slow')
""",
            _SLOW_TO_LOAD,
        ),
    ],
    ids=[
        'an object',
        'what the module held',
        'an object, after an alarm',
        'the verifier says so in an error of its own',
        'the verifier says so of a script',
        'the verifier says so after an alarm',
    ],
)
def test_what_fails_after_a_limit_counts_only_without_a_pool(ask: str, answer: str) -> None:
    more = f'import os\n{_ASK}{ask}'
    here = graded('return ask(path)', answer, more=more)
    assert (here.score, here.error_type) == (0.0, 'solution_error'), here.output
    for pool in ('in_a_pool', 'in_an_executor'):
        there = graded(f'return {pool}(ask, path)', answer, more=more)
        assert (there.has_verdict, there.error_type) == (False, 'runtime_error'), there.output


_LOOKS = """
def ask(path):
    return load_solution(path).f(0) == 0


def look(path):
    try:
        return ask(path)
    except TimeoutError:
        return None


def find_a_fault(path):
    if load_solution(path).f(1) != 1:
        raise SolutionError('wrong at 1')
"""
_WRAPS = """
    try:
        return in_an_executor(ask, path)
    except Exception as exc:
        raise SolutionError(f'a case failed: {exc}') from exc
"""
_SAYS_SLOW = """
    if (right := in_a_pool(look, path)) is None:
        raise SolutionError('too slow')
    if not right:
        raise SolutionError('wrong')
"""
_SAYS_WRONG = """
    if not in_an_executor(look, path):
        raise SolutionError('wrong')
"""
_SAYS_HOW_MANY = """
    class TooFew(SolutionError):
        def __init__(self, made):
            self.made = made

    if not in_an_executor(look, path):
        raise TooFew(0)
"""
_SAYS_WHAT_IS_EXCUSED = """
    class Wrong(SolutionError):
        excused = ['case 3']

    if not in_an_executor(look, path):
        raise Wrong('wrong')
"""


@pytest.mark.parametrize(
    ('check', 'fails'),
    [
        (_WRAPS, 'int("no")'),
        (_SAYS_SLOW, '7'),
        (_SAYS_WRONG, '7'),
        (_SAYS_HOW_MANY, '7'),
        (_SAYS_WHAT_IS_EXCUSED, '7'),
    ],
    ids=['wraps what comes', 'too slow', 'wrong', 'its own kind', 'its own kind, with a list'],
)
def test_what_the_first_process_says_counts_unless_a_limit_came_before(
    check: str, fails: str
) -> None:
    slow = graded(check, _SLOW_AT_FIRST, more=_LOOKS)
    assert (slow.has_verdict, slow.error_type) == (False, 'runtime_error'), slow.output
    wrong = graded(check, f'def f(n):\n    return {fails}\n', more=_LOOKS)
    assert (wrong.score, wrong.error_type) == (0.0, 'solution_error'), wrong.output


def test_a_fault_that_another_process_finds_counts() -> None:
    slow_then_wrong = _SLOW_AT_FIRST.replace('return n\n', 'return 7\n')
    check = 'in_a_pool(look, path) or in_a_pool(find_a_fault, path)'
    result = graded(check, slow_then_wrong, more=_LOOKS)
    assert (result.score, result.error_type) == (0.0, 'solution_error'), result.output


def test_so_does_the_verifiers_own_clock_if_it_was_first() -> None:
    check = """
    with ProcessPoolExecutor(1, mp_context=context) as pool:  # whose end waits for the answer's
        if wait([pool.submit(look, path)], timeout=0.1).not_done:
            raise SolutionError('too slow')
"""
    more = f'from concurrent.futures import wait\n{_LOOKS}'
    result = graded(check, _SLOW_AT_FIRST, more=more, case_timeout=3)
    assert (result.score, result.error_type) == (0.0, 'solution_error'), result.output


def test_what_failed_before_the_limit_counts() -> None:
    more = """
def ask(path):
    module, failed = load_solution(path), None
    for n in range(2):
        try:
            module.f(n)
        except TimeoutError:
            pass
        except SolutionError as exc:
            failed = exc
    raise failed
"""
    fails = 'import time\n\ndef f(n):\n    time.sleep(9) if n else int("no")\n'
    result = graded('return in_an_executor(ask, path)', fails, more=more)
    assert (result.score, result.error_type) == (0.0, 'solution_error'), result.output


def test_a_verifier_that_catches_all_there_gives_the_same_part_as_without_a_pool() -> None:
    more = """
def ask(path):
    module, good = load_solution(path), 0
    for n in range(4):
        try:
            good += module.f(n) == n
        except SolutionError:
            pass
    return good / 4
"""
    part = 'import time\n\ndef f(n):\n    time.sleep(0 if n else 9)\n    return n // (n != 1)\n'
    for check in ('return ask(path)', 'return in_an_executor(ask, path)'):
        assert graded(check, part, more=more).score == 0.5


def test_so_does_a_start_that_failed_but_not_an_error_of_the_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(solution_runtime, '_cut_off', False)

    def excused_after(error: Exception) -> tuple[bool, bool]:
        def call() -> None:
            raise error

        with pytest.raises(type(error)):
            solution_runtime._unless_cut_off(call)
        plain = solution_runtime.SolutionError('no')
        return plain._excused, solution_runtime._remote_exception('KeyError', 'a')._excused

    assert excused_after(solution_runtime._remote_exception('KeyError', 'a')) == (False, False)
    assert excused_after(solution_runtime._not_started_again('none left')) == (True, True)
