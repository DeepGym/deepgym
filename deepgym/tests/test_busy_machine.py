"""The limits of a call and of a run on a busy machine: they count the time in which the answer
could work, not what it waited for a CPU that others used. Nor may it wait on purpose."""

from __future__ import annotations

import functools
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import pytest

from deepgym import DeepGym, solution_runtime
from deepgym.models import Environment, RunResult
from deepgym.solution_runtime import (
    NoNamespaceError,
    SolutionTimeoutError,
    _Solution,
    _Usage,
    case_timeout,
    load_solution,
    run_solution,
)

_SLEEPS = 'import time\n\ndef f(seconds):\n    time.sleep(seconds)\n    return seconds\n'


def _pretend(patch: pytest.MonkeyPatch, tell: Callable[[float], _Usage | None]) -> None:
    """Have the system tell this for every solution, given the seconds since the first look."""
    start = time.monotonic()

    def usage(roots: Iterable[int], beside: Iterable[int]) -> _Usage | None:
        if (told := tell(time.monotonic() - start)) is None:
            return None
        return told._replace(solutions=dict.fromkeys(roots, told.solutions[1]))

    patch.setattr(solution_runtime, '_usage', usage)
    patch.setattr(solution_runtime, '_solutions', lambda roots: None)
    patch.setattr(solution_runtime, '_clock', solution_runtime._Clock())
    patch.setenv('DEEPGYM_STRETCH', '60')


def _told(
    waited: float, *, wants: bool = False, share: float = 1.0, group: float = 0.0, others: float = 0
) -> _Usage:
    """What a system tells of solutions with one thread."""
    return _Usage(
        time.monotonic(), group, group + others, {1: _Solution({1: waited}, wants, share)}
    )


@pytest.fixture(params=[0.9, 0.0], ids=['busy', 'free'])
def waits(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> float:
    """The share of its time in which each solution waits for a CPU that others have."""
    _pretend(monkeypatch, lambda passed: _told(request.param * passed, others=passed))
    return request.param


@pytest.fixture
def looks(waits: float, monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """When each look at that system came."""
    looks, usage = [], solution_runtime._usage

    def look(*asked: Iterable[int]) -> _Usage | None:
        looks.append(time.monotonic())
        return usage(*asked)

    monkeypatch.setattr(solution_runtime, '_usage', look)
    return looks


def _look_first(looks: list[float]) -> None:
    """Have the first of the *looks* come as the next solution begins."""
    looks.clear()
    solution_runtime._clock._due = 0.0


def _ended_in_time(limit: float, waits: float, looks: list[float]) -> bool:
    """Whether a solution that began with the first of the *looks* had its *limit* and no more.

    At most three looks come after its time is up, and a machine that stands still makes them late.
    So one that waited for nothing may have had much more by the clock.
    """
    return all((1 - waits) * (at - looks[0]) < limit for at in looks[:-3])


def _module(folder: Path, source: str) -> str:
    (path := folder / 'solution.py').write_text(source, encoding='utf-8')
    return str(path)


def test_a_call_waits_for_a_cpu_at_no_cost(
    tmp_path: Path, waits: float, looks: list[float], capfd: pytest.CaptureFixture[str]
) -> None:
    solution = load_solution(_module(tmp_path, _SLEEPS))
    with case_timeout(0.5):
        if waits:
            assert solution.f(1.5) == 1.5
            assert not capfd.readouterr().err
        _look_first(looks)
        with pytest.raises(SolutionTimeoutError, match=r'^solution call exceeded 0\.5s$'):
            solution.f(60)
    assert not solution_runtime._clock.meters  # it is ended, so no look need ask for it
    assert _ended_in_time(0.5, waits, looks)
    had = r'0\.[5-9]s' if waits else r'(?!0\.[0-4])\d\.\ds'
    said = rf'Time limit: a call reached its limit\. The call had {had} and used 0\.\ds of CPU time'
    more = r'; it waited [3-6]\.\ds more for a CPU, which does not count' if waits else ''
    assert re.fullmatch(f'{said}{more}\\.\n', capfd.readouterr().err)


@pytest.mark.parametrize(
    ('tell', 'wrong'),
    [
        (lambda passed: _told(passed, wants=True), 'waited'),
        (lambda passed: _told(passed, wants=True, group=passed, others=passed), 'waited'),
        # The time between two looks may count, and no more of the 60 seconds.
        (lambda passed: _told(0.0 if passed < 0.5 else 60.0, others=passed), r'waited \d\d'),
        (lambda passed: _told(passed, others=passed, share=0.0), 'waited'),
        (
            lambda passed: _told(passed, others=passed)._replace(
                solutions={1: _Solution({}, False)}
            ),
            'waited',
        ),
        (lambda passed: None, 'waited'),
    ],
    ids=['nobody else', 'its own doing', 'saved up', 'no share', 'a lower rank', 'unknown'],
)
@pytest.mark.parametrize('limit', ['call', 'run'])
def test_waiting_counts_only_if_others_had_the_cpus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    tell: Callable[[float], _Usage | None],
    wrong: str,
    limit: str,
) -> None:
    _pretend(monkeypatch, tell)
    solution = load_solution(_module(tmp_path, _SLEEPS))
    if limit == 'run':
        monkeypatch.setenv('DEEPGYM_DEADLINE', str(time.time() + 1))
    with case_timeout(1 if limit == 'call' else 60), pytest.raises(SolutionTimeoutError):
        solution.f(60)
    said = capfd.readouterr().err
    assert 'Time limit: ' in said and not re.search(wrong, said)


def test_a_solution_wants_a_cpu_from_its_call_to_the_last_look_that_says_so() -> None:
    meter = solution_runtime._Meter(1)
    meter.close()
    meter.at = meter.since = 0.0  # its call
    waited = []
    for at, told, wants in [
        (1, 0.0, True),
        (2, 0.0, True),
        (3, 2.25, False),  # that wait is over, so it is told now. It counts from the last look on
        (4, 2.5, True),
        (5, 2.5, True),
        (6, 2.75, False),
    ]:
        waited.append(meter.see(at, _Solution({1: told}, wants)))
    # Between one look that says so and one that does not, the system's own word counts.
    assert waited == [1, 1, 1, 0.25, 1, 0.25]
    meter.wait.settle(free=4)  # the judge and all that it has started were at work for the rest
    assert meter.wait.seconds == 4


def test_what_a_new_thread_has_waited_counts_from_its_birth() -> None:
    """An answer that works in one short thread after another is met by each look with a new one."""
    meter = solution_runtime._Meter(1)
    meter.close()
    meter.at, meter.since = 0.0, None
    assert meter.see(1, _Solution({7: 0.2}, False)) == 0.2
    assert meter.see(2, _Solution({7: 0.2, 8: 0.5}, False)) == 0.5
    assert meter.see(3, _Solution({9: 60.0}, False)) == 1  # it is as old as that, but was not met


def test_a_call_ends_only_by_a_last_look(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Looks are rare where many programs run. The one before this call met a solution without any.
    looks = []

    def tell(passed: float) -> _Usage:
        looks.append(passed)
        return _told(0.0, wants=len(looks) > 1, others=passed)

    _pretend(monkeypatch, tell)
    solution = load_solution(_module(tmp_path, _SLEEPS))
    solution_runtime._clock._due = math.inf
    del looks[1:]  # those of a slow load
    for _ in range(20):
        solution.f(0)
    assert len(looks) == 1
    with case_timeout(0.5):
        assert solution.f(1.5) == 1.5


def test_a_call_that_ends_during_the_last_look_has_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    look = 0.5
    _pretend(monkeypatch, lambda passed: time.sleep(look))
    solution = load_solution(_module(tmp_path, _SLEEPS))
    with case_timeout(1):
        assert solution.f(1.2) == 1.2
        # Where every limit goes by the clock, that is exact, and no last look lets an answer in.
        monkeypatch.setenv('DEEPGYM_STRETCH', '0')
        solution_runtime._clock._due, look = math.inf, 4
        with pytest.raises(SolutionTimeoutError):
            solution.f(4)


class _MyOwnLimitError(Exception):
    pass


@pytest.mark.usefixtures('no_garbage_collection')
@pytest.mark.parametrize('error', [TimeoutError, _MyOwnLimitError])
@pytest.mark.parametrize('kind', ['call', 'script', 'look'])
def test_a_verifiers_own_alarm_arrives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, error: type[Exception]
) -> None:
    def ring(number: int, frame: object) -> None:
        raise error('my own limit')

    path = _module(tmp_path, f'{_SLEEPS}\nif __name__ == "__main__":\n    f(60)\n')
    solution = load_solution(path)
    if kind == 'look':  # Each outlasts the alarm, and the start that follows it looks once more.
        for system in ('_linux_usage', '_macos_usage'):
            monkeypatch.setattr(solution_runtime, system, lambda *_: time.sleep(2))
    before = signal.signal(signal.SIGALRM, ring)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.5)
        with pytest.raises(error, match='^my own limit$') as raised:
            run_solution(path, timeout=5) if kind == 'script' else solution.f(60)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)
    assert type(raised.value) is error


def test_a_call_has_nothing_of_the_time_before_it(monkeypatch: pytest.MonkeyPatch) -> None:
    # Only the look in the second call finds that the solution wants a CPU. Nobody knows whether it
    # did between the two calls, so the run has nothing of that time either.
    looks = []

    def tell(passed: float) -> _Usage:
        looks.append(_told(0.0, wants=len(looks) == 1, others=passed))
        return looks[-1]

    _pretend(monkeypatch, tell)
    monkeypatch.setattr(solution_runtime._clock, 'reported', True)
    meter = solution_runtime._Meter(1)
    assert meter.allow(1, lambda wait: True) is None
    solution_runtime._clock._due = math.inf
    time.sleep(0.9)
    start = time.monotonic()
    assert meter.allow(0.3, lambda wait: bool(time.sleep(wait))) >= 0.3
    for wait in (meter.wait, solution_runtime._clock.wait):
        assert 0 < wait.seconds <= looks[1].at - start


@pytest.mark.parametrize('failed', [0, 1, 2], ids=['at once', 'after a pause', 'after two'])
def test_each_moment_from_one_script_to_the_next_counts_once(
    monkeypatch: pytest.MonkeyPatch, failed: int
) -> None:
    """What a script waits for a CPU, a pause for want of a namespace, and the start of the next
    script put off the deadline, each by its own time."""
    _pretend(monkeypatch, lambda passed: _told(0.0, wants=True, others=9 * passed))
    monkeypatch.setenv('DEEPGYM_ISOLATION', '{"kind": "none", "no_fork": true}')
    clock, failures = solution_runtime._clock, iter([NoNamespaceError] * failed)
    monkeypatch.setattr(clock, 'reported', True)

    def start() -> None:
        clock.starts()
        time.sleep(0.2)
        if failure := next(failures, None):
            raise failure
        clock.started(solution_runtime._Meter(2))

    first = solution_runtime._Meter(1)
    clock.look(at_once=True)
    began = clock.told.at
    time.sleep(0.3)
    clock.look(at_once=True)
    first.close()
    solution_runtime._until_it_starts(start)
    time.sleep(0.3)
    clock.look(at_once=True)

    assert solution_runtime._put_off() == pytest.approx(clock.told.at - began, abs=0.1)


def test_without_a_stretch_every_limit_goes_by_the_clock(
    tmp_path: Path, looks: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    # As in a session, or in a task that was exported to Harbor.
    monkeypatch.setenv('DEEPGYM_STRETCH', '0')
    solution = load_solution(_module(tmp_path, _SLEEPS))
    _look_first(looks)
    with case_timeout(0.5), pytest.raises(SolutionTimeoutError):
        solution.f(60)
    assert _ended_in_time(0.5, 0, looks)


def test_a_script_waits_for_a_cpu_at_no_cost(
    tmp_path: Path, waits: float, looks: list[float]
) -> None:
    # It reads its input late, of which a pipe holds the first part only.
    late = f'time.sleep({1.5 if waits else 60})'
    script = _module(tmp_path, f'import sys, time\n{late}\nprint(len(sys.stdin.read()))\n')
    _look_first(looks)
    if waits:
        assert run_solution(script, input='x' * 300_000, timeout=0.5).stdout == '300000\n'
    else:
        with pytest.raises(subprocess.TimeoutExpired, match=r'timed out after 0\.5 seconds'):
            run_solution(script, input='x' * 300_000, timeout=0.5)
        assert _ended_in_time(0.5, waits, looks)


@pytest.mark.parametrize('kind', ['calls', 'scripts'])
@pytest.mark.parametrize('busy', [True, False], ids=['busy', 'free'])
def test_a_run_waits_for_a_cpu_up_to_its_stretch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    busy: bool,
    kind: str,
) -> None:
    _pretend(monkeypatch, lambda passed: _told(passed * busy, wants=busy, others=passed))
    if kind == 'calls':
        solution, takes = load_solution(_module(tmp_path, _SLEEPS)), 0.05
        step = functools.partial(solution.f, takes)
    else:
        takes = 1
        step = functools.partial(run_solution, _module(tmp_path, 'import time\ntime.sleep(1)\n'))
        step()  # so that this machine has shown that it can start one
    start, done, clock = time.monotonic(), 0, solution_runtime._clock
    clock._idle = clock.wait.seconds = 0.0  # as if the run began now
    monkeypatch.setenv('DEEPGYM_BEGAN', str(time.time()))
    monkeypatch.setenv('DEEPGYM_DEADLINE', str(time.time() + 2))
    monkeypatch.setenv('DEEPGYM_STRETCH', '2')

    with pytest.raises(SolutionTimeoutError):
        while time.monotonic() - start < 10:
            step()
            done += 1

    # Two seconds of its own, and what its steps waited if the machine is busy, up to its stretch.
    # What it did shows that it had no more, also where a slow machine ends it late.
    waited = solution_runtime._put_off()
    assert waited >= (min(2, 0.9 * takes * done) if busy else 0)
    assert time.monotonic() - start >= 2 + waited and done <= (4 if busy else 2) / takes
    ended = 'longest time by the clock' if waited == 2 else 'limit'
    assert f'Time limit: the run reached its {ended}. ' in capfd.readouterr().err


@pytest.mark.parametrize(
    ('alone', 'beside', 'ended', 'used', 'others'),
    [
        (True, {7: 1.0, 8: 3.3}, {}, 0.2, 1.8),
        (True, {7: 1.0, 8: 2.0}, {}, 1.5, 0.5),  # all are there still, so nobody else did it
        (True, {7: 1.0}, {7: 3.3}, 0.1, 1.8),  # 7 had started 8, and saw it end
        (True, {7: 1.0}, {}, 0.1, 0.5),  # nobody tells what 8 had used
        (False, {7: 1.0}, {7: 3.3}, 0.2, 1.8),
        (False, {7: 1.0}, {}, 1.5, 0.5),
    ],
)
def test_what_nobody_tells_of_is_the_answers_unless_it_was_alone(
    alone: bool, beside: dict[int, float], ended: dict[int, float], used: float, others: float
) -> None:
    own = {os.getpid(): None, 3: 3}
    before = dict(zip(own, (1, 0.5), strict=True)) | {7: 1, 8: 2}
    after = dict(zip(own, (1.01, 0.59), strict=True)) | beside
    was = _Usage(0.0, 10, 20, {}, True, before, dict.fromkeys(before, 0.0), own)
    now = _Usage(0.4, 11.5, 22, {}, alone, after, dict.fromkeys(after, 0.0) | ended, own)
    clock = solution_runtime._Clock()
    clock._settle(was, now, {})
    assert (clock.wait.used, clock.wait.others) == (pytest.approx(used), pytest.approx(others))


_Start = Callable[[str], 'subprocess.Popen[str]']


@pytest.fixture
def start() -> Iterator[_Start]:
    """Start a script, and end it after the test."""
    started = []

    def run(script: str) -> subprocess.Popen[str]:
        command = [sys.executable, '-c', script]
        started.append(subprocess.Popen(command, stdout=subprocess.PIPE, text=True))
        return started[-1]

    yield run
    for process in started:
        process.kill()
        process.communicate()


@pytest.mark.parametrize('works', [True, False], ids=['works', 'sleeps'])
def test_this_system_tells_what_a_process_does_with_its_time(start: _Start, works: bool) -> None:
    does = 'while True: pass' if works else 'time.sleep(60)'
    process = start(f'import time\nprint(flush=True)\n{does}')
    process.stdout.readline()  # it has begun
    pid = process.pid
    before = solution_runtime._usage([pid], ())
    time.sleep(1)
    after = solution_runtime._usage([pid], ())
    passed = after.at - before.at
    waited = after.solutions[pid].waited[pid] - before.solutions[pid].waited[pid]
    if works:  # its last wait shows only once it is over
        assert after.solutions[pid].wants
        assert waited + after.group - before.group > passed / 2
    else:
        assert not after.solutions[pid].wants and waited < passed / 2


_MANY_THREADS = """import hashlib, threading, time

data, end = b'x' * 1_000_000, time.monotonic() + 1

def work():
    while time.monotonic() < end:
        hashlib.sha256(data).digest()  # without Python's own lock, so that they all want a CPU

for thread in [threading.Thread(target=work) for _ in range(64)]:
    thread.start()
while threading.active_count() > 1:
    time.sleep(0.01)
print(flush=True)
time.sleep(60)
"""


def test_a_call_that_sleeps_has_nothing_of_what_was_waited_before(
    start: _Start, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(solution_runtime, '_clock', clock := solution_runtime._Clock())
    process = start(_MANY_THREADS)
    meter = solution_runtime._Meter(process.pid)
    process.stdout.readline()
    clock.look(at_once=True)
    waited = meter.wait.seconds
    for _ in range(5):
        time.sleep(0.1)
        clock.look(at_once=True)
    assert meter.wait.seconds - waited < 0.1


_LEAVES_A_CHILD = """import os, sys, time

if os.fork() == 0:
    if os.fork():
        os._exit(0)
    while time.process_time() < 1:
        pass
    print(os.getpid(), flush=True)
time.sleep(60)
"""


@pytest.mark.skipif(sys.platform != 'linux', reason='elsewhere a solution is one process')
def test_a_child_that_left_its_parent_is_known_by_its_user(
    start: _Start, monkeypatch: pytest.MonkeyPatch
) -> None:
    process = start(_LEAVES_A_CHILD)
    left = int(process.stdout.readline())
    try:
        told = solution_runtime._usage([process.pid], ())
        assert told.alone and told.ran[left] >= 1 and left not in told.cases
        monkeypatch.setenv('DEEPGYM_ISOLATION', json.dumps({'kind': 'user', 'uid': os.getuid()}))
        told = solution_runtime._usage([process.pid], ())
        assert not told.alone and left not in told.ran
    finally:
        os.kill(left, signal.SIGKILL)


@pytest.mark.skipif(sys.platform != 'linux', reason='elsewhere a solution is one process')
def test_a_solution_that_starts_processes_is_not_alone(start: _Start) -> None:
    script = (
        'import subprocess, time\n'
        'sleep = ["sleep", "60"]\n'
        'print(*[subprocess.Popen(sleep, stdout=subprocess.DEVNULL).pid for _ in range(3)])\n'
    )
    process = start(f'{script}print(flush=True)\ntime.sleep(60)')
    started = [int(pid) for pid in process.stdout.readline().split()]
    process.stdout.readline()
    alone = solution_runtime._usage([process.pid], ()).alone
    for pid in started:
        os.kill(pid, signal.SIGKILL)
    assert not alone


@pytest.mark.skipif(sys.platform != 'linux', reason='elsewhere a solution is one process')
def test_what_the_judge_starts_itself_leaves_a_solution_alone(start: _Start) -> None:
    sleeping = [start('import time; time.sleep(60)').pid for _ in range(5)]
    assert solution_runtime._usage(sleeping[:1], ()).alone


@pytest.mark.skipif(sys.platform != 'linux', reason='macOS has no control groups')
@pytest.mark.parametrize('said', ['4:cpu,cpuacct:/user.slice\n', '0::/of/another/world\n', ''])
def test_a_system_without_a_control_group_of_version_2_tells_nothing(
    start: _Start, monkeypatch: pytest.MonkeyPatch, said: str
) -> None:
    read, pid = solution_runtime._read, start('import time; time.sleep(60)').pid
    assert solution_runtime._usage([pid], ())
    monkeypatch.setattr(
        solution_runtime, '_read', lambda path: said if path == '/proc/self/cgroup' else read(path)
    )
    assert solution_runtime._usage([pid], ()) is None


@pytest.mark.skipif(sys.platform != 'linux', reason='macOS tells it at one go')
def test_a_look_that_meets_nobody_who_wants_a_cpu_looks_again(
    start: _Start, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid = start('import time; time.sleep(60)').pid
    looks = [{pid: _Solution({}, wants)} for wants in (False, True)]
    monkeypatch.setattr(solution_runtime, '_linux_solutions', lambda roots: looks.pop(0))
    assert solution_runtime._usage([pid], ()).solutions[pid].wants


@pytest.mark.skipif(sys.platform != 'linux', reason='macOS tells it at one go')
@pytest.mark.parametrize('limit', ['_MOST_THREADS', '_MOST_PROCESSES'])
def test_what_is_too_much_for_a_look_tells_nothing(
    start: _Start, monkeypatch: pytest.MonkeyPatch, limit: str
) -> None:
    monkeypatch.setattr(solution_runtime, limit, 0)
    assert solution_runtime._usage([start('import time; time.sleep(60)').pid], ()) is None


_LOWERS_ITSELF = {
    'not at all': '',
    'nice': 'os.nice(19)',
    'policy': 'os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))',
    'CPUs': 'os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})',
    'session': "os.setsid(); open('/proc/self/autogroup', 'w').write('19')",
}


@pytest.mark.parametrize('how', _LOWERS_ITSELF)
def test_who_lowers_its_own_rank_waits_by_its_own_doing(start: _Start, how: str) -> None:
    if sys.platform != 'linux' and how not in ('not at all', 'nice'):
        pytest.skip('only Linux has it')
    if how == 'session' and not os.path.exists('/proc/self/autogroup'):
        pytest.skip('this kernel gives a session no rank')
    if how == 'CPUs' and len(os.sched_getaffinity(0)) == 1:
        pytest.skip('it cannot have fewer CPUs')
    process = start(f'import os\n{_LOWERS_ITSELF[how]}\nprint(flush=True)\nwhile True: pass\n')
    process.stdout.readline()
    told = solution_runtime._usage([process.pid], ()).solutions[process.pid]
    assert bool(told.waited and told.share) == told.wants == (how == 'not at all')


@pytest.fixture
def one_busy_cpu(one_cpu: None, start: _Start) -> None:
    """With three programs that never rest."""
    for _ in range(3):
        start('while True: pass')


_ONE_CALL = Environment(
    task='t',
    verifier_code=(
        'import time\n'
        'from deepgym_solution import SolutionError, load_solution\n\n'
        'def verify(solution_path, test_cases_path=None):\n'
        '    solution, start = load_solution(solution_path), time.monotonic()\n'
        '    try:\n'
        '        passed = solution.f()\n'
        '    except SolutionError:\n'
        '        passed = False\n'
        "    took = f'{time.monotonic() - start:.1f}'\n"
        "    return {'score': float(passed), 'passed': passed, 'details': took}\n"
    ),
    case_timeout=1,
)
_WORKS = (
    'import time\n\ndef f():\n    while time.process_time() < 0.7:\n        pass\n    return True\n'
)
_IN_THREADS = """import threading, time

def work():
    while time.thread_time() < 0.1:
        pass

def f():
    for _ in range(7):
        thread = threading.Thread(target=work)
        thread.start()
        thread.join()
    return True
"""
_SPINS = 'def f():\n    while True:\n        pass\n'
_SLEEPS_FOR_EVER = 'import time\n\ndef f():\n    time.sleep(600)\n'
_ITS_OWN = """import os

def f():
    for _ in range(20):
        if os.fork() == 0:
            if os.fork():
                os._exit(0)  # so its child has lost its parent
            break
    while True:
        pass
"""


_UNSEEN = """import os, signal, time

def f():
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)  # so what they have used is told of nobody
    while True:
        for _ in range(3):
            if os.fork() == 0:
                while time.process_time() < 0.02:
                    pass
                os._exit(0)
        until = time.monotonic() + 0.05
        while time.monotonic() < until:
            pass
"""


@pytest.mark.skipif(sys.platform != 'linux', reason='only Linux holds a program to one CPU')
class TestOnOneCpu:
    """The same with real programs. Those beside it leave the answer about a quarter of the CPU."""

    @staticmethod
    def _run(answer: str) -> tuple[RunResult, float]:
        result = DeepGym(mode='local').run(_ONE_CALL, answer)
        return result, float(result.output)

    @pytest.mark.parametrize('answer', [_WORKS, _IN_THREADS], ids=['at one go', 'in threads'])
    def test_a_right_answer_has_its_time(self, one_busy_cpu: None, answer: str) -> None:
        result, took = self._run(answer)
        assert result.score == 1.0 and took > 1

    def test_the_runs_of_a_batch_have_their_time(self, one_cpu: None) -> None:
        batch = DeepGym(mode='local').run_batch(_ONE_CALL, [_WORKS] * 5, max_parallel=5)
        said = [result.stderr for result in batch.results]
        assert [result.score for result in batch.results] == [1.0] * 5, said

    def test_one_has_no_more_by_what_nobody_saw_end(self, one_cpu: None) -> None:
        result, took = self._run(_UNSEEN)
        assert result.score == 0.0 and took < 2.5

    def test_an_endless_one_ends_after_it(self, one_busy_cpu: None) -> None:
        result, took = self._run(_SPINS)
        assert result.score == 0.0 and took > 2
        assert 'more for a CPU, which does not count' in result.stderr

    def test_one_that_sleeps_has_no_more(self, one_busy_cpu: None) -> None:
        result, _ = self._run(_SLEEPS_FOR_EVER)
        assert result.score == 0.0 and 'a call reached its limit' in result.stderr, result.stderr
        # It too waits for the CPU until it sleeps, a moment that grows with what else is at work.
        # If half of its sleep were such a wait, it would have a second more, as long as its limit.
        waited = re.search(r'it waited (\d+\.\d)s more for a CPU', result.stderr)
        assert waited is None or float(waited[1]) < 0.5, result.stderr

    def test_nor_has_one_that_waits_for_its_own_processes(self, one_busy_cpu: None) -> None:
        result, took = self._run(_ITS_OWN)
        assert result.score == 0.0 and took < 3
