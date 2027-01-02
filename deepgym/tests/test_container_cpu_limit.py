"""What Linux tells of the time that a container's CPU limit or the host of a virtual machine takes,
and how a run's result names it. What the clock makes of it is in test_busy_crowd.py."""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Iterable
from pathlib import Path

import pytest

from deepgym import DeepGym, solution_runtime
from deepgym.models import Environment
from deepgym.solution_runtime import SolutionTimeoutError, _Solution, _Usage, case_timeout

only_linux = pytest.mark.skipif(sys.platform != 'linux', reason='only Linux tells of it')
_KEPT = 'usage_usec 7000000\nnr_throttled 3\nthrottled_usec {}\nnr_bursts 0\n'


@pytest.fixture
def files(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """What these files of the system say. All others are as they are."""
    files, read = {}, solution_runtime._read
    monkeypatch.setattr(
        solution_runtime, '_read', lambda path: files.get(os.path.normpath(path)) or read(path)
    )
    return files


@pytest.mark.parametrize(
    ('group', 'seconds'),
    [('/', 0.25), ('/pod', 1.75), ('/pod/judge', 1.75), ('/pod/judge/inner', 4.75)],
)
def test_the_limit_of_each_group_around_the_judge_is_known(
    files: dict[str, str], group: str, seconds: float
) -> None:
    for folder, kept in {'': 250_000, '/pod': 1_500_000, '/pod/judge/inner': 3_000_000}.items():
        files[f'/sys/fs/cgroup{folder}/cpu.stat'] = _KEPT.format(kept)
    files['/sys/fs/cgroup/pod/judge/cpu.stat'] = 'usage_usec 7000000\n'  # it has no limit
    assert solution_runtime._throttled(f'/sys/fs/cgroup{group}') == seconds


def test_groups_that_tell_of_no_limit_have_kept_nothing(files: dict[str, str]) -> None:
    files['/sys/fs/cgroup/cpu.stat'] = files['/sys/fs/cgroup/pod/cpu.stat'] = 'usage_usec 7\n'
    assert solution_runtime._throttled('/sys/fs/cgroup/pod/gone') == 0


@only_linux
def test_a_look_takes_in_what_the_host_and_the_limit_have_taken(files: dict[str, str]) -> None:
    [group] = [e[3:] for e in Path('/proc/self/cgroup').read_text().splitlines() if e[:3] == '0::']
    ticks, told = os.sysconf('SC_CLK_TCK'), []
    own = Path(os.path.normpath(f'/sys/fs/cgroup{group}'))  # the group is '/' in a container
    files |= {f'{around}/cpu.stat': _KEPT.format(0) for around in own.parents}
    for stolen, kept in (100, 0), (100 + 3 * ticks, 2_000_000):
        files['/proc/stat'] = f'cpu 10 20 30 99999 99999 40 50 {stolen} 5 5\ncpu0 1 1 1 1\n'
        files[f'{own}/cpu.stat'] = _KEPT.format(kept)
        told.append(solution_runtime._usage([], ()))
    assert told[0].machine == pytest.approx(250 / ticks)
    assert told[1].machine - told[0].machine == pytest.approx(3)
    assert told[1].throttled - told[0].throttled == pytest.approx(2)


_WHY = ", as its container's CPU limit held it back"


def test_the_result_says_that_the_limit_held_an_answer_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """Each call for itself. Where others use more than the limit keeps back, nobody knows which of
    them it was."""
    at, others, throttled = time.monotonic(), 0.0, 0.0
    each_second = {'others': 0.0, 'throttled': 1.0}

    def usage(roots: Iterable[int], beside: Iterable[int]) -> _Usage:
        nonlocal at, others, throttled
        passed, at = time.monotonic() - at, time.monotonic()
        others += passed * each_second['others']
        throttled += passed * each_second['throttled']
        solutions = dict.fromkeys(roots, _Solution({1: 0.75 * at}, False))
        return _Usage(at, 0.0, others, solutions, throttled=throttled)

    monkeypatch.setattr(solution_runtime, '_usage', usage)
    monkeypatch.setattr(solution_runtime, '_solutions', lambda roots: None)
    monkeypatch.setattr(solution_runtime, '_clock', solution_runtime._Clock())
    monkeypatch.setenv('DEEPGYM_STRETCH', '60')
    (path := tmp_path / 'solution.py').write_text('import time\n\nf = time.sleep\n')
    solution = solution_runtime.load_solution(str(path))
    with case_timeout(0.5):
        solution.f(1)
        for why, rates in ('', (0.9, 0.8)), (_WHY, (0.0, 1.0)):
            each_second |= zip(each_second, rates, strict=True)
            with pytest.raises(SolutionTimeoutError):
                solution.f(60)
            assert f's more for a CPU{why}, which does not count.' in capfd.readouterr().err


def test_a_run_says_it_too(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(solution_runtime, '_clock', clock := solution_runtime._Clock())
    # Else all that this process has waited for a CPU since it was started is the run's.
    monkeypatch.setattr(solution_runtime, '_judge_waited', lambda: 0.0)
    for name, seconds in {'BEGAN': -17, 'DEADLINE': -7}.items():
        monkeypatch.setenv(f'DEEPGYM_{name}', str(time.time() + seconds))
    monkeypatch.setenv('DEEPGYM_STRETCH', '20')
    clock.wait.add(5.0)
    clock.wait.settle(free=5.0, throttled=5.0)
    assert solution_runtime._is_over()
    assert f' more for its start and for a CPU{_WHY}, which does not' in capfd.readouterr().err


def test_a_wait_without_any_limit_is_never_due_to_one() -> None:
    """The system tells of all programs and of each in different steps, so others may seem to have
    used a bit less than nothing."""
    wait = solution_runtime._Wait()
    wait.settle(free=1.0, used=0.5, others=-0.01)
    assert not wait.by_limit()
    then = wait.told()
    wait.settle(free=1.0, others=0.5, throttled=0.6)
    assert wait.by_limit() and wait.by_limit(then)
    then = wait.told()
    wait.settle(free=1.0, others=0.5)
    assert not wait.by_limit(then)


@only_linux
def test_an_answer_can_change_nothing_that_tells_the_judge_of_its_waits() -> None:
    """The judge reads these files itself. The system writes them, and an answer that could set a
    limit would only hold itself back."""
    solution = """import os

def f():
    opened = []
    for name in ('/proc/stat', '/proc/self/cgroup', '/sys/fs/cgroup/cgroup.procs',
                 '/sys/fs/cgroup/cpu.stat', '/sys/fs/cgroup/cpu.max'):
        try:
            os.close(os.open(name, os.O_WRONLY))
            opened.append(name)
        except OSError:
            pass
    return opened
"""
    verifier = """
from deepgym_solution import load_solution

def verify(path, _=None):
    opened = load_solution(path).f()
    return {'score': float(opened == []), 'passed': opened == [], 'details': str(opened)}
"""
    result = DeepGym(mode='local').run(Environment(task='t', verifier_code=verifier), solution)
    assert result.passed, (result.output, result.stderr)
