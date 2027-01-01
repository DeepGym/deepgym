"""The judge learns of the end of a script from the system where that tells it, and otherwise looks
for it. Either way it has the script's exit code and output, or ends it at its limit."""

from __future__ import annotations

import errno
import math
import os
import signal
import subprocess
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from deepgym import solution_runtime
from deepgym.solution_runtime import SolutionTimeoutError, run_solution


def _refuses(pid: int, flags: int = 0) -> int:
    raise OSError(errno.ENOSYS, 'not here')


@pytest.fixture(params=['as it is', 'refused', 'unknown'], autouse=True)
def pidfd(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """What the system does if it is asked for a file that tells of the end of a process."""
    if request.param == 'refused':
        monkeypatch.setattr(os, 'pidfd_open', _refuses, raising=False)
    elif request.param == 'unknown':
        monkeypatch.delattr(os, 'pidfd_open', raising=False)
        # From 3.15 on, Python's own subprocess asks for one too, unless it knew none at its start.
        monkeypatch.setattr(subprocess, '_CAN_USE_PIDFD_OPEN', False, raising=False)
    return request.param


@pytest.fixture(autouse=True)
def nothing_is_left(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """After a test each process that it started is gone, and each file closed."""
    started, popen = [], solution_runtime._popen
    monkeypatch.setattr(
        solution_runtime,
        '_popen',
        lambda *args, **options: [proc := popen(*args, **options), started.append(proc)][0],
    )
    files = len(os.listdir('/dev/fd'))
    yield
    solution_runtime._stop_watcher()
    assert started
    for proc in started:
        assert proc.returncode is not None
        with pytest.raises(ProcessLookupError):
            os.kill(proc.pid, 0)
    assert len(os.listdir('/dev/fd')) == files


@pytest.fixture
def script(tmp_path: Path) -> Callable[[str], str]:
    def write(text: str) -> str:
        path = tmp_path / 'solution.py'
        path.write_text(text, encoding='utf-8')
        return str(path)

    return write


@pytest.mark.parametrize(
    ('ends', 'code'), [('sys.exit(3)', 3), ('os._exit(0)', 0), ('os.kill(os.getpid(), 9)', -9)]
)
def test_a_script_that_ends_has_its_exit_code_and_output(
    script: Callable[[str], str], ends: str, code: int
) -> None:
    done = run_solution(script(f'import os, sys\nprint("out", flush=True)\n{ends}\n'), timeout=20)
    assert (done.returncode, done.stdout) == (code, 'out\n')


def test_a_limit_may_be_infinite(script: Callable[[str], str]) -> None:
    done = run_solution(script('import time\ntime.sleep(0.3)\nprint("out")\n'), timeout=math.inf)
    assert done.stdout == 'out\n'


def test_a_script_that_does_not_end_is_ended_at_its_limit(script: Callable[[str], str]) -> None:
    start = time.monotonic()
    with pytest.raises(SolutionTimeoutError):
        run_solution(script('import time\ntime.sleep(60)\n'), timeout=0.3)
    assert time.monotonic() - start < 20


def test_a_script_that_ends_just_at_its_limit_ran_out_of_time_or_has_its_exit_code(
    script: Callable[[str], str],
) -> None:
    path, start = script('import sys, time\ntime.sleep(0.2)\nsys.exit(7)\n'), time.monotonic()
    run_solution(path, timeout=20)
    took = time.monotonic() - start
    for step in range(10):
        try:
            assert run_solution(path, timeout=took * (0.8 + step / 25)).returncode == 7
        except SolutionTimeoutError:
            pass


def test_an_alarm_of_the_verifier_stays_its_own_while_the_judge_waits_for_the_rest(
    script: Callable[[str], str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def rings(signum: int, frame: object) -> None:
        raise TimeoutError('by the verifier')

    def goes_off(process: int, thread: str = '') -> list[int]:
        if killed:  # The clock asks before that.
            signal.raise_signal(signal.SIGALRM)
        return []

    killed, kill = [], solution_runtime._kill
    monkeypatch.setattr(solution_runtime, '_kill', lambda proc: killed.append(kill(proc)))
    here = (os.getpid(), solution_runtime._since(os.getpid()))
    monkeypatch.setattr(solution_runtime, '_process_1', lambda launcher: here)
    monkeypatch.setattr(solution_runtime, '_children', goes_off)
    before = signal.signal(signal.SIGALRM, rings)
    try:
        with pytest.raises(TimeoutError, match='^by the verifier$'):
            run_solution(script('print("out")\n'), timeout=20)
    finally:
        signal.signal(signal.SIGALRM, before)


def test_the_end_is_known_long_before_the_next_look_at_the_clock(
    script: Callable[[str], str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(solution_runtime._clock, 'pause', lambda: 60.0)
    start = time.monotonic()
    run_solution(script('import time\ntime.sleep(0.3)\n'), timeout=100)
    assert time.monotonic() - start < 30


def test_the_judge_looks_for_the_end_only_if_the_system_does_not_tell(
    script: Callable[[str], str], pidfd: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = script('import time\ntime.sleep(0.3)\n')
    run_solution(path, timeout=20)  # what only the first one starts is not counted
    looks, wait = [], subprocess.Popen.wait
    monkeypatch.setattr(
        subprocess.Popen,
        'wait',
        lambda proc, timeout=None: [looks.append(timeout), wait(proc, timeout)][1],
    )
    run_solution(path, timeout=20)
    told = pidfd == 'as it is' and hasattr(os, 'pidfd_open')
    assert (len(looks) == 1) is told  # one when it has ended, to reap it
