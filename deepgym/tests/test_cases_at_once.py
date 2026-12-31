"""A verifier may ask the answer about several cases at once, in threads or processes of its own.
Each case has its whole limit then, whatever the others do, and no more than that. The run has the
time that its CPUs need for all of them."""

from __future__ import annotations

import sys

import pytest

from deepgym import DeepGym
from deepgym.models import Environment, RunResult

only_linux = pytest.mark.skipif(sys.platform != 'linux', reason='only Linux tells of them')

_AT_ONCE = """
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from deepgym_solution import load_solution

kept = []

def ask(job):
    path, case = job
    kept.append(load_solution(path))
    return kept[-1].f(case) == case

def verify(path, _=None):
    with {pool}(2) as pool:
        return all(pool.map(ask, [(path, case) for case in range({cases})]))
"""
_WORKS = """import threading, time

def work(seconds):
    until = time.thread_time() + seconds
    while time.thread_time() < until:
        pass

"""


@only_linux
@pytest.mark.usefixtures('one_cpu')
@pytest.mark.parametrize('pool', ['ThreadPoolExecutor', 'ProcessPoolExecutor'])
class TestOnOneCpu:
    """Two cases at once share the CPU, so each takes twice as long by the clock."""

    @staticmethod
    def _run(pool: str, answer: str, cases: int = 2, **limits: int) -> RunResult:
        verifier = _AT_ONCE.format(pool=pool, cases=cases)
        env = Environment(task='t', verifier_code=verifier, **limits)
        return DeepGym(mode='local').run(env, _WORKS + answer)

    def test_each_case_has_its_whole_limit(self, pool: str) -> None:
        result = self._run(pool, 'def f(case):\n    work(0.7)\n    return case\n', case_timeout=1)
        assert result.score == 1.0, result.stderr

    def test_what_earlier_cases_leave_resting_takes_nothing(self, pool: str) -> None:
        answer = """
def rest():
    while True:
        time.sleep(0.01)

def f(case):
    threading.Thread(target=rest, daemon=True).start()
    work(0.6)
    return case
"""
        result = self._run(pool, answer, cases=6, case_timeout=1)
        assert result.score == 1.0, result.stderr

    def test_one_that_is_too_slow_has_no_more(self, pool: str) -> None:
        answer = 'def f(case):\n    work(0.7 if case else 1.4)\n    return case\n'
        result = self._run(pool, answer, case_timeout=1)
        assert result.score == 0.0 and 'a call reached its limit' in result.stderr

    def test_a_run_has_no_more_by_keeping_the_cpu_busy_itself(self, pool: str) -> None:
        """One case waits, as the other one has three threads. All of it takes the CPU 2.8 s."""
        answer = """
def f(case):
    others = [threading.Thread(target=work, args=(0.7,)) for _ in range(2 * case)]
    for thread in others:
        thread.start()
    work(0.7)
    for thread in others:
        thread.join()
    return case
"""
        runs = (self._run(pool, answer, timeout=2, case_timeout=9) for _ in range(9))
        # On a busy machine the 2 s can be over before the second process has the answer at all.
        result = next(run for run in runs if run.error_type != 'sandbox_error')
        assert result.score == 0.0 and 'the run reached its' in result.stderr


@only_linux
@pytest.mark.usefixtures('one_cpu')
@pytest.mark.parametrize(
    'ways',
    [
        'first(path); return f(path)',
        'with Pool(1) as one: one.submit(first, path).result(); return f(path)',
        'first(path)\n    with Pool(1) as one: return one.submit(f, path).result()',
        'with Pool(1) as one, Pool(1) as two: one.submit(first, path).result(); '
        'return two.submit(f, path).result()',
        'threading.Thread(target=lambda: [first(path), time.sleep(9)], daemon=True).start()'
        '\n    while not deepgym_solution._clock.meters: time.sleep(0.01)'
        '\n    with Pool(1) as one: return one.submit(f, path).result()',
    ],
    ids=[
        'in one process',
        'the first one in a pool',
        'the second one in a pool',
        'in two pools',
        'the second one in a pool that begins as the first one does',
    ],
)
def test_what_a_solution_does_after_its_call_counts_for_the_next_one(ways: str) -> None:
    """The first call leaves a thread that works for 3 s. The next one, of another solution, needs
    0.7 s of its limit of 1 s, and the CPU does both."""
    verifier = f"""
import threading, time
from concurrent.futures import ProcessPoolExecutor
import deepgym_solution

Pool, kept = ProcessPoolExecutor, []

def first(path):
    kept.append(deepgym_solution.load_solution(path))
    kept[0].leave()

def f(path):
    return deepgym_solution.load_solution(path).f(1) == 1

def verify(path, _=None):
    {ways}
"""
    answer = """
def leave():
    threading.Thread(target=work, args=(3,), daemon=True).start()

def f(case):
    work(0.7)
    return case
"""
    env = Environment(task='t', verifier_code=verifier, case_timeout=1)
    result = DeepGym(mode='local').run(env, _WORKS + answer)
    assert not result.passed and 'a call reached its limit' in result.stderr
