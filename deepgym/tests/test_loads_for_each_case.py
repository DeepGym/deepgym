"""A verifier may load the answer anew for each case. What it keeps of a module keeps that at work.
A module of which it keeps nothing ends with the next load, or many of them fill a sandbox."""

from __future__ import annotations

import contextlib
import functools
import gc
import json
import subprocess
import sys
import time
import weakref
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from deepgym import solution_runtime as runtime

_ANSWER = """
import subprocess, sys

class Count:
    n = 0
    def up(self):
        self.n += 1
        return self.n

up = Count().up

def counts():
    return [Count()]

def leave():
    subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])

if __name__ == '__main__':
    print('ran')
"""


@pytest.fixture
def answer(tmp_path: Path) -> str:
    (path := tmp_path / 'answer.py').write_text(_ANSWER)
    return str(path)


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[subprocess.Popen]:
    """The processes that answers were started as, with a clock and a list of modules that know
    of no others: another test may have left one in a cycle."""
    procs = []

    def popen(*args: object, real: Callable = runtime._popen, **options: object) -> object:
        procs.append(real(*args, **options))
        return procs[-1]

    monkeypatch.setattr(runtime, '_popen', popen)
    monkeypatch.setattr(runtime, '_many', runtime._FEW)
    monkeypatch.setattr(runtime, '_clock', runtime._Clock())
    monkeypatch.setattr(runtime, '_modules', weakref.WeakSet())
    return procs


def _at_work(started: list[subprocess.Popen]) -> int:
    return sum(proc.poll() is None for proc in started)


@pytest.mark.parametrize('way', ['load_solution', 'load_files', 'and a script'])
def test_a_load_for_each_case_leaves_two_at_most(
    answer: str, started: list[subprocess.Popen], way: str
) -> None:
    """The last one is still there while the next is loaded."""
    load = functools.partial(runtime.load_solution, answer)
    if way == 'load_files':
        load = functools.partial(runtime.load_files, {'answer.py': _ANSWER}, 'answer.py')
    most = 0
    for _ in range(6):
        module = load()
        assert module.up() == 1
        if way == 'and a script':
            assert runtime.run_solution(answer).stdout == 'ran\n'
        most = max(most, _at_work(started), len(runtime._clock.meters))
    assert most == 2


def test_those_in_a_cycle_do_not_pile_up(answer: str, started: list[subprocess.Popen]) -> None:
    """Python finds a cycle late, and test code that runs in a module's namespace makes one."""
    most = 0
    gc.disable()
    try:
        for _ in range(10):
            namespace = runtime.solution_namespace(runtime.load_solution(answer))
            exec('def check():\n    assert up() == 1\n\ncheck()', namespace)
            most = max(most, _at_work(started))
    finally:
        gc.enable()
    assert most <= 5


def test_a_system_that_tells_the_clock_nothing_keeps_no_module(
    answer: str, started: list[subprocess.Popen], monkeypatch: pytest.MonkeyPatch
) -> None:
    """What is raised holds all who called, and a cycle with it would stay for a while."""
    nothing = functools.partial(runtime._ask, lambda read=runtime._read: read('/nowhere'))
    monkeypatch.setattr(runtime, '_usage', lambda *_: nothing())
    gc.disable()
    try:
        for _ in range(3):
            runtime.load_solution(answer)
    finally:
        gc.enable()
    assert _at_work(started) == 1


def test_a_verifier_that_keeps_many_pays_for_few_looks(
    answer: str, started: list[subprocess.Popen], monkeypatch: pytest.MonkeyPatch
) -> None:
    looks = []
    monkeypatch.setattr(gc, 'collect', lambda: looks.append(_at_work(started)))
    kept = [runtime.load_solution(answer) for _ in range(9)]
    assert looks == [4, 8]
    assert [module.up() for module in kept] == [1] * 9


@pytest.mark.parametrize(
    ('keep', 'up'),
    [
        pytest.param(lambda module: module, lambda kept: kept.up(), id='module'),
        pytest.param(lambda module: module.up, lambda kept: kept(), id='function'),
        pytest.param(lambda module: module.Count(), lambda kept: kept.up(), id='object'),
        pytest.param(lambda module: module.counts(), lambda kept: kept[0].up(), id='in a list'),
        pytest.param(runtime.solution_namespace, lambda kept: kept['up'](), id='namespace'),
    ],
)
def test_what_is_kept_of_a_module_keeps_it_at_work(
    answer: str, keep: Callable, up: Callable
) -> None:
    kept = keep(runtime.load_solution(answer))
    assert up(kept) == 1
    for _ in range(3):
        assert runtime.load_solution(answer).up() == 1
    assert up(kept) == 2


def test_threads_that_load_at_once_do_not_end_each_others(answer: str) -> None:
    def cases(_: int) -> list[int]:
        said = []
        for _ in range(4):
            module = runtime.load_solution(answer)
            said += [module.up(), module.up()]
        return said

    with ThreadPoolExecutor(6) as pool:
        assert list(pool.map(cases, range(6))) == [[1, 2] * 4] * 6


@pytest.mark.parametrize(
    'work',
    [
        pytest.param(
            'for _ in range(3): module = runtime.load_solution(path); assert module.up() == 1',
            id='with modules of its own',
        ),
        pytest.param(
            'with contextlib.suppress(runtime.SolutionError): runtime._popen = full; module.up()',
            id='that cannot start one',
        ),
    ],
)
def test_a_forked_worker_does_not_end_that_of_its_parent(answer: str, work: str) -> None:
    """Not when it lets go of its copy, nor when it ends itself."""
    verifier = f"""
import contextlib, os, sys
from deepgym import solution_runtime as runtime
path = {answer!r}
module = runtime.load_solution(path)
assert module.up() == 1

def full(*args, **options):
    raise BlockingIOError

if not (worker := os.fork()):
    {work}
    sys.exit()
assert os.waitpid(worker, 0)[1] == 0
assert module.up() == 2
"""
    subprocess.run([sys.executable, '-c', verifier], check=True, timeout=60)


def test_in_a_container_none_of_the_others_ends_with_it(
    answer: str, started: list[subprocess.Popen], monkeypatch: pytest.MonkeyPatch
) -> None:
    """There all of them have one user, so only its own group is named to kill."""
    ended = []
    monkeypatch.setattr(
        runtime, '_sweep_solver_user', lambda *whom, alone=False: ended.append((*whom, alone))
    )
    for _ in range(3):
        runtime.load_solution(answer)
    runtime._end_modules()
    assert ended == [(proc.pid, True) for proc in started]


def test_as_the_answers_user_only_that_group_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    isolation = {'kind': 'user', 'prefix': ['as-that-user']}
    monkeypatch.setenv('DEEPGYM_ISOLATION', json.dumps(isolation))
    ran = []
    monkeypatch.setattr(
        subprocess, 'Popen', lambda command, **_: contextlib.nullcontext(ran.append(command))
    )
    runtime._sweep_solver_user(4321, alone=True)
    assert ran == [['as-that-user', 'bash', '-c', 'kill -9 -4321']]


def test_a_load_ends_all_that_the_verifier_let_go_of(
    answer: str, started: list[subprocess.Popen]
) -> None:
    kept = [runtime.load_solution(answer) for _ in range(3)]
    del kept
    runtime.load_solution(answer)
    assert _at_work(started) == 1


def test_a_start_that_ends_the_last_one_counts(
    answer: str, started: list[subprocess.Popen], monkeypatch: pytest.MonkeyPatch
) -> None:
    """That one could work until then, so this start is not free as the first one is."""

    def may_work(clock: runtime._Clock) -> bool:
        return any(meter.works for meter in clock.meters.values())  # as if nothing outlived one

    monkeypatch.setattr(runtime._Clock, '_may_work', may_work)
    runtime.load_solution(answer)
    free = runtime._clock._without_work()
    runtime.load_solution(answer)
    assert runtime._clock._without_work() == free


def test_one_that_did_not_load_ends_at_once(answer: str, started: list[subprocess.Popen]) -> None:
    Path(answer).write_text('1 +')
    with pytest.raises(SyntaxError):
        runtime.load_solution(answer)
    assert not _at_work(started)


@pytest.mark.parametrize(
    'way',
    [
        pytest.param('kept = load_solution(path)', id='kept'),
        pytest.param('load_solution(path)', id='let go of'),
        pytest.param('case = []; case += [case, load_solution(path)]; del case', id='in a cycle'),
    ],
)
def test_at_the_verifiers_end_every_module_ends(answer: str, way: str) -> None:
    """Before its watcher does, which would end them too."""
    verifier = f"""
import gc
from deepgym import solution_runtime
from deepgym.solution_runtime import load_solution
started, start, path = [], solution_runtime._popen, {answer!r}

def noted(*args, **options):
    started.append(start(*args, **options))
    return started[-1]

solution_runtime._popen = noted
solution_runtime._stop_watcher = lambda: print([proc.returncode is None for proc in started])
{way}
gc.collect()
"""
    command = [sys.executable, '-c', verifier]
    run = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert run.stdout == '[False]\n', run.stderr


def test_what_it_has_started_ends_with_it(answer: str, started: list[subprocess.Popen]) -> None:
    runtime.load_solution(answer).leave()
    assert _at_work(started) == 1  # Python may find that nobody holds it in the midst of a lock.
    runtime.load_solution(answer)
    until = time.monotonic() + 10  # The system takes note of an end a moment later.
    while runtime._group_exists(started[0].pid) and time.monotonic() < until:
        time.sleep(0.05)
    assert not runtime._group_exists(started[0].pid)
