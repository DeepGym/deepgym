"""What the clock of a judge knows of all solutions of its run, and what it makes of that. What it
means to a verifier is in test_cases_at_once.py."""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from deepgym import DeepGym, solution_runtime
from deepgym.models import Environment
from deepgym.solution_runtime import _Usage

only_linux = pytest.mark.skipif(sys.platform != 'linux', reason='only Linux tells of them')


@pytest.mark.parametrize(
    ('until', 'cpus', 'seconds', 'unknown', 'work', 'run'),
    [
        (math.inf, 4, 1, 0.0, (0.25, 0.75), 0.425),
        (math.inf, 2, 1, 0.0, (0.25, 0.75), 0.1),
        (math.inf, 0.5, 1, 0.0, (0.25, 0.75), 0.0),
        (math.inf, 0.5, 3, 0.0, (0.25, 0.75), 1.2),
        (math.inf, 4, 1, 0.15, (0.4, 0.9), 0.35),
        (math.inf, 4, 1, -0.15, (0.2, 0.7), 0.5),
        (math.inf, 4, 1, -2.0, (0.2, 0.7), 1.0),
        (0.3, 4, 1, 0.0, (0.25, 0.75), 0.425),
        (0.1, 4, 1, 0.0, (0.9, 0.75), 0.425),
        (-0.1, 4, 1, 0.0, (0.9, 1.4), 0.1),
        (None, 4, 1, 0.0, (0.9, 1.4), 0.1),
    ],
    ids=[
        'more CPUs than cases',
        'two CPUs',
        'half a CPU',
        'half a CPU for longer',
        'some work of nobody known',
        'less than its processes tell',
        'less than nothing',
        'the third call has just ended',
        'it had ended before the first one began',
        'it had ended before the last look',
        'nobody told of it',
    ],
)
def test_each_case_waits_while_other_cases_have_the_cpus(
    monkeypatch: pytest.MonkeyPatch,
    until: float | None,
    cpus: float,
    seconds: float,
    unknown: float,
    work: tuple[float, float],
    run: float,
) -> None:
    """Meanwhile a run with three solutions works for 1.8 s, and somebody else (9) for 2 s. The
    judge does 0.05 s of that, its solutions 2 and 3 do 0.2 and 0.7 s, and solution 6 of the
    verifier's other process (5) 0.65 s. That one was in a call *until* then. Solutions 4 and 7 do
    0.1 s each before they end. The looks cost the judge 0.03 s more, and process 5 itself works for
    0.4 s, which none of these has asked for."""
    monkeypatch.setattr(solution_runtime, '_cpus', lambda: cpus)
    monkeypatch.setattr(solution_runtime, '_clock', clock := solution_runtime._Clock())
    meters = [solution_runtime._Meter(root) for root in (2, 3)]
    meters[0].call, meters[1].call = (0.2, math.inf), (-5.0, math.inf)
    waits = [meter.wait for meter in meters] + [clock.wait]
    for wait in waits:
        wait.add(seconds)
    judge, clock._looks = os.getpid(), 0.03
    ran = {judge: 8.0, 2: 1.0, 3: 2.0, 4: 3.0, 5: 0.5, 6: 4.0, 7: 5.0, 9: 6.0}
    cases = {pid: pid for pid in ran if pid != 9} | {judge: None, 5: None}
    was = _Usage(0.0, 90.0, 99.0, {}, False, ran, dict.fromkeys(ran, 0.0), cases)
    ran = {judge: 8.08, 2: 1.2, 3: 2.7, 5: 0.9, 6: 4.65, 9: 8.0}
    ended = dict.fromkeys(ran, 0.0) | {judge: 3.1, 5: 5.1}
    cases = {pid: cases[pid] for pid in ran if pid in cases}
    asked = {} if until is None else {6: until}
    done = 4.23 + unknown
    by_run = max(0.0, done - 2.43)
    now = _Usage(seconds, 90 + done, 99 + done, {}, False, ran, ended, cases, asked)

    clock._settle(was, now, clock.meters)

    waited = [max(0.0, seconds - own) for own in work]
    assert [wait.seconds for wait in waits] == pytest.approx([*waited, run])
    assert [wait.used for wait in waits] == pytest.approx([*work, by_run])
    others = [done - own for own in (*work, by_run)]
    assert [wait.others for wait in waits] == pytest.approx(others)


@pytest.mark.parametrize(
    ('isolation', 'has_ended', 'charged'),
    [
        ('{"uid": 4321}', 'one of this judge', [0.0, 0.5]),
        ('{"uid": 4321}', 'one of another process', [0.0, 0.5]),
        ('{"uid": 4321}', 'none', [0.5, 1.0]),
        ('{}', 'none, and only the verifier starts any', [0.0, 0.0]),
    ],
)
def test_what_has_ended_is_of_another_solution_only_if_one_has(
    monkeypatch: pytest.MonkeyPatch, isolation: str, has_ended: str, charged: list[float]
) -> None:
    """Twice the judge is told of the 0.5 s of an ended program that nobody knew."""
    monkeypatch.setenv('DEEPGYM_ISOLATION', isolation)
    monkeypatch.setattr(solution_runtime, '_clock', clock := solution_runtime._Clock())
    meter, judge = solution_runtime._Meter(2), os.getpid()
    if has_ended == 'one of this judge':
        solution_runtime._Meter(3).close()

    def look(at: int) -> _Usage:
        theirs = {4: 4} if has_ended == 'one of another process' and at == 0 else {}
        cases = {judge: None, 2: 2, **theirs}
        ran = dict.fromkeys(cases, 0.0)
        return _Usage(at, at / 2, at, {}, False, ran, {**ran, judge: at / 2}, cases)

    for at, used in enumerate(charged):
        clock._settle(look(at), look(at + 1), clock.meters)
        assert meter.wait.used == used


def test_a_run_goes_by_the_cases_that_are_asked_not_by_all_solutions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In a second solution 2 works for 0.6 s. The last call of the other one ended before that."""
    monkeypatch.setattr(solution_runtime, '_cpus', lambda: 4)
    monkeypatch.setattr(solution_runtime, '_clock', clock := solution_runtime._Clock())
    solution_runtime._Meter(2)
    solution_runtime._Meter(3).call = -2.0, -1.0
    clock.wait.add(1.0)

    def look(at: float, used: float) -> _Usage:
        ran = {os.getpid(): 0.0, 2: used, 3: 0.0}
        cases = {os.getpid(): None, 2: 2, 3: 3}
        return _Usage(at, used, used, {}, True, ran, dict.fromkeys(ran, 0.0), cases)

    clock._settle(look(0.0, 0.0), look(1.0, 0.6), clock.meters)
    assert clock.wait.seconds == pytest.approx(0.4)


def test_a_glance_is_only_at_those_that_may_have_waited(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(solution_runtime, '_clock', clock := solution_runtime._Clock())
    monkeypatch.setattr(solution_runtime, '_solutions', lambda roots: met.append([*roots]))
    met, meters = [], [solution_runtime._Meter(root) for root in (2, 3, 4)]
    meters[0].call = meters[0].at - 2, meters[0].at - 1
    meters[1].call = meters[1].at - 2, meters[1].at + 1  # over by now, but nobody has met it since
    clock._glance()
    assert met == [[3, 4]]


def test_what_a_solution_has_started_is_its_own() -> None:
    """The first process (1) has started 2 and 3 as well. Solution 4 of the latter has started 5 and
    6. Nobody has told of 7, whose session is its own, nor of 9."""
    parent_and_session = {
        1: (0, 1),
        2: (1, 1),
        3: (1, 1),
        4: (3, 4),
        5: (4, 4),
        6: (5, 6),
        7: (1, 7),
        8: (7, 7),
        9: (0, 1),
    }
    stats = {pid: ['S', str(p), str(pid), str(s)] for pid, (p, s) in parent_and_session.items()}
    cases = {1: None, 2: None, 3: None, 4: 4, 5: 4, 6: 4}
    assert solution_runtime._cases(stats, {1: None, 4: 4}) == cases
    assert solution_runtime._cases(stats, {1: None, 4: 4, 7: None}) == {**cases, 7: None, 8: None}


_FIRST = """import os, subprocess, sys, time

if os.fork() == 0:
    if os.fork():
        os._exit(0)
    of_its_own = 'import subprocess; print(subprocess.Popen(["sleep", "60"]).pid, flush=True)'
    solution = subprocess.Popen(
        [sys.executable, '-c', f'{of_its_own}; import time; time.sleep(60)'],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    print(os.getpid(), solution.pid, solution.stdout.readline(), flush=True)
time.sleep(60)
"""


@pytest.fixture
def another() -> Iterator[tuple[int, list[int]]]:
    """A solution of this process, and three programs that it has not started: the first process of
    a verifier, a solution of that one, and what the solution has started."""
    command = [sys.executable, '-c', _FIRST]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
        those = [int(pid) for pid in process.stdout.readline().split()]
        try:
            yield process.pid, those
        finally:
            for pid in (process.pid, *those):
                os.kill(pid, signal.SIGKILL)


@only_linux
@pytest.mark.parametrize('user', [True, False], ids=['in a sandbox', 'here'])
def test_the_solutions_of_the_verifiers_other_processes_are_known(
    another: tuple[int, list[int]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, user: bool
) -> None:
    own, (first, *those) = another
    monkeypatch.setattr(solution_runtime, '_ALONE', 1)
    if user:  # What is of that user and of no known solution may be one of this judge's.
        monkeypatch.setenv('DEEPGYM_ISOLATION', json.dumps({'kind': 'user', 'uid': os.getuid()}))
    for name, said in {'FIRST': first, 'NOTES': tmp_path, 'BEGAN': 1.5}.items():
        monkeypatch.setitem(solution_runtime._TOLD, f'DEEPGYM_{name}', str(said))

    told = solution_runtime._usage([own], ())
    assert [told.cases[pid] for pid in (own, first, os.getpid())] == [own, None, None]
    assert told.cases.keys().isdisjoint(those) and user is told.ran.keys().isdisjoint(those)

    note = tmp_path / f'.asked-1.5-{first}-{solution_runtime._since(first)}-{those[0]}'
    note.touch()
    os.utime(note, (0, 7))
    monkeypatch.setitem(solution_runtime._TOLD, 'DEEPGYM_FIRST', '0')  # The note tells of it, too.
    told = solution_runtime._usage([own], ())
    assert [told.cases[pid] for pid in (own, first, *those)] == [own, None, those[0], those[0]]
    assert told.ran.keys() == told.ended.keys() >= {*those}
    assert told.asked == {those[0]: 7} and told.alone is not user


@only_linux
@pytest.mark.parametrize('cases', [1, 3])
@pytest.mark.parametrize('pool', ['ThreadPoolExecutor', 'ProcessPoolExecutor'])
def test_a_judge_knows_the_solutions_that_are_asked(pool: str, cases: int) -> None:
    verifier = f"""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import deepgym_solution

together = multiprocessing.Barrier({cases})

def count(path):
    solution = deepgym_solution.load_solution(path)
    solution.f()
    together.wait()
    deepgym_solution._clock.look(at_once=True)
    together.wait()
    return len(deepgym_solution._clock.told.asked.keys() | deepgym_solution._clock.meters.keys())

def verify(path, _=None):
    with {pool}({cases}) as pool:
        return [*pool.map(count, [path] * {cases})] == [{cases}] * {cases}
"""
    env = Environment(task='t', verifier_code=verifier)
    result = DeepGym(mode='local').run(env, 'def f(): pass')
    assert result.passed, result.output


@only_linux
def test_a_look_is_not_too_much_with_many_answers_that_rest() -> None:
    """They have more than 20 threads, and so has the answer that is asked with all of them."""
    verifier = """
import deepgym_solution

clock = deepgym_solution._clock

def told(most, path=None):
    deepgym_solution._MOST_THREADS = most
    kept.extend(deepgym_solution.load_solution(path) for _ in range(6 if path else 0))
    clock.look(at_once=True)
    return clock.told is not None

kept = []

def verify(path, _=None):
    return [told(1, path), told(20), kept[0].f(1) == 1, told(20)] == [False, True, True, True]
"""
    env = Environment(task='t', verifier_code=verifier)
    result = DeepGym(mode='local').run(env, 'def f(x): return x')
    assert result.passed, result.output


def test_each_process_of_a_verifier_knows_the_first_one() -> None:
    verifier = """
import multiprocessing, os
import deepgym_solution

os.environ.clear()

def first(_):
    return int(deepgym_solution._TOLD['DEEPGYM_FIRST'])

def verify(path, _=None):
    with multiprocessing.get_context('spawn').Pool(1) as pool:
        return first(0) == os.getpid() and pool.map(first, [0]) == [os.getpid()]
"""
    result = DeepGym(mode='local').run(Environment(task='t', verifier_code=verifier), '')
    assert result.passed, result.output
