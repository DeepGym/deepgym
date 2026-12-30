"""The clock of a run up to the first line of an answer: what it leaves out, and what it says. With
whole runs that is in ``test_first_start.py``."""

from __future__ import annotations

import functools
import json
import re
import time
from collections.abc import Iterable
from pathlib import Path

import pytest

from deepgym import solution_runtime
from deepgym.solution_runtime import _STARTED

_RIGHT = 'def f():\n    return 1\n\n\nif __name__ == "__main__":\n    print(f())\n'
_LEAVES_NOTHING = '{"kind": "none", "no_fork": true}'
"""An isolation in which no process of an answer outlives it."""


def test_the_processes_of_a_verifier_share_the_moment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each has a clock of its own."""

    def now(pid: int, clock: solution_runtime._Clock) -> None:
        monkeypatch.setattr('os.getpid', lambda: pid)
        monkeypatch.setattr(solution_runtime, '_clock', clock)

    def clocks() -> list[solution_runtime._Clock]:
        return [solution_runtime._Clock() for _ in range(3)]

    monkeypatch.setattr(solution_runtime, '_judge_waited', lambda: 5.0)
    monkeypatch.setattr(solution_runtime, '_usage', lambda roots, beside: None)
    monkeypatch.setattr(solution_runtime, '_solutions', lambda roots: None)
    monkeypatch.setenv('DEEPGYM_NOTES', str(tmp_path))
    monkeypatch.setenv('DEEPGYM_ISOLATION', _LEAVES_NOTHING)
    for began in ('100.0', '200.0'):  # the next run in this folder begins anew
        monkeypatch.setenv('DEEPGYM_BEGAN', began)
        first, second, late = clocks()
        for pid, clock in ((1, first), (2, second)):
            now(pid, clock)
            clock.starts()
        time.sleep(0.3)
        now(3, late)
        assert late.put_off() == 5.0
        for pid, clock in ((1, first), (2, second), (3, late)):
            now(pid, clock)
            if clock is late:
                clock.starts()
            time.sleep(0.6)
            clock.started(meter := solution_runtime._Meter(pid))
            meter.close()
        first_start = 5.0 + 0.3 + 0.6
        assert (first.put_off(), second.put_off()) == pytest.approx((first_start,) * 2, abs=0.25)
        assert late.put_off() == 0.0
        # A later start of the first one, by now with others beside it.
        now(1, first)
        first.starts()
        time.sleep(0.3)
        assert first.put_off() == pytest.approx(first_start, abs=0.25)


def test_a_worker_that_takes_over_a_solution_notes_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A forked one has the clock of its verifier, with a module that is at work. When that module
    ends, the verifier has to know of the worker's."""
    monkeypatch.setattr(solution_runtime, '_usage', lambda roots, beside: None)
    monkeypatch.setattr(solution_runtime, '_judge_waited', lambda: 0.0)
    monkeypatch.setenv('DEEPGYM_NOTES', str(tmp_path))
    monkeypatch.setenv('DEEPGYM_ISOLATION', _LEAVES_NOTHING)
    monkeypatch.setenv('DEEPGYM_BEGAN', '100.0')
    clock = solution_runtime._Clock()
    monkeypatch.setattr(solution_runtime, '_clock', clock)
    monkeypatch.setattr('os.getpid', lambda: 1)
    clock.starts()
    clock.started(module := solution_runtime._Meter(7))
    monkeypatch.setattr('os.getpid', lambda: 2)  # the worker
    clock.starts()
    clock.started(theirs := solution_runtime._Meter(8))
    theirs.close()  # in the worker's own clock it stays
    monkeypatch.setattr('os.getpid', lambda: 1)
    module.close()
    clock.starts()
    before = clock.put_off()
    time.sleep(0.2)
    assert clock.put_off() == before


@pytest.mark.parametrize(
    ('isolation', 'idles'),
    [
        ({'kind': 'bwrap'}, True),
        ({'kind': 'none'}, False),
        ({'kind': 'none', 'no_fork': True}, True),
    ],
)
def test_a_later_start_counts_where_an_answer_can_leave_a_process_behind(
    monkeypatch: pytest.MonkeyPatch, isolation: dict[str, object], idles: bool
) -> None:
    """That could go on meanwhile."""
    monkeypatch.setenv('DEEPGYM_ISOLATION', json.dumps(isolation))
    clock = solution_runtime._Clock()
    clock.starts()
    assert clock.idles  # the first one
    clock.reported, clock._since = True, None
    clock.starts()
    assert clock.idles == idles


def test_after_a_start_that_failed_the_time_counts_again(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('DEEPGYM_ISOLATION', _LEAVES_NOTHING)
    clock = solution_runtime._Clock()
    monkeypatch.setattr(solution_runtime, '_clock', clock)
    clock.starts()
    meter = solution_runtime._Meter(7)
    time.sleep(0.2)
    meter.close()
    left_out = clock.put_off()
    time.sleep(0.2)
    assert left_out >= 0.2 and clock.put_off() == left_out


def test_the_system_tells_what_the_judge_waited(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('DEEPGYM_BEGAN', raising=False)
    assert solution_runtime._judge_waited() == 0.0  # nobody noted when the run began
    # The system counts from the start of the process, which was before the run.
    monkeypatch.setattr(solution_runtime, '_read', lambda path: '5 99000000000 7')
    monkeypatch.setattr(solution_runtime, '_macos_process', lambda pid: (5.0, 99.0))
    monkeypatch.setenv('DEEPGYM_BEGAN', str(time.time() - 100))
    assert solution_runtime._judge_waited() == 99.0
    monkeypatch.setenv('DEEPGYM_BEGAN', str(time.time() - 2))
    assert 2 <= solution_runtime._judge_waited() < 4


@pytest.mark.parametrize(
    ('timeout', 'stretch', 'before', 'left'),
    [
        (1, 2, 0.0, 2.0),  # the run can be put off by two seconds, and then has its whole one
        (1, 2, 1.5, 0.5),
        (1, 2, 5.0, 0.0),
        (20, 40, 0.0, 30.0),  # no start may take longer than that
        (20, 3, 0.0, 20.0),  # a caller that can't wait longer: so it goes by the clock
        (20, 3, 5.0, 15.0),
        (20, 0, 5.0, 15.0),
    ],
)
def test_how_long_a_start_may_take(
    monkeypatch: pytest.MonkeyPatch, timeout: int, stretch: int, before: float, left: float
) -> None:
    clock = solution_runtime._Clock()
    monkeypatch.setattr(solution_runtime, '_clock', clock)
    monkeypatch.setenv('DEEPGYM_STRETCH', str(stretch))
    monkeypatch.setenv('DEEPGYM_DEADLINE', str(time.time() - before + timeout))
    clock._waited, clock._since = 0.0, time.time() - before
    assert solution_runtime._left_to_start() == pytest.approx(left, abs=0.3)


@pytest.fixture
def crowded(monkeypatch: pytest.MonkeyPatch) -> solution_runtime._Clock:
    """The clock of a run whose solutions wait all the time, for others."""

    def tell(roots: Iterable[int], beside: Iterable[int] = ()) -> solution_runtime._Usage:
        now = time.monotonic()
        waits = {root: solution_runtime._Solution({root: now}, True) for root in roots}
        return solution_runtime._Usage(now, 0.0, now, waits)

    clock = solution_runtime._Clock()
    monkeypatch.setattr(solution_runtime, '_clock', clock)
    monkeypatch.setattr(solution_runtime, '_usage', tell)
    monkeypatch.setattr(solution_runtime, '_solutions', lambda roots: tell(roots).solutions)
    monkeypatch.setenv('DEEPGYM_STRETCH', '60')
    monkeypatch.setenv('DEEPGYM_DEADLINE', str(time.time() + 60))
    return clock


def test_what_a_process_waits_while_it_starts_counts_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, crowded: solution_runtime._Clock
) -> None:
    """It is in the time of each start already."""
    monkeypatch.setenv('DEEPGYM_ISOLATION', _LEAVES_NOTHING)
    monkeypatch.setattr(solution_runtime, '_STARTED', f'import time; time.sleep(1); {_STARTED}')
    (path := tmp_path / 'solution.py').write_text(_RIGHT, encoding='utf-8')
    start = time.monotonic()
    for _ in range(2):
        solution_runtime.run_solution(str(path))
    crowded.look(at_once=True)
    assert crowded._idle >= 2
    assert crowded.put_off() <= time.monotonic() - start


@pytest.mark.parametrize('pause', [0.1, 5], ids=['looks', 'only a last look'])
@pytest.mark.parametrize('way', ['load_solution', 'run_solution'])
def test_a_later_start_has_what_its_run_is_put_off_meanwhile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    crowded: solution_runtime._Clock,
    way: str,
    pause: float,
) -> None:
    """It was cut off with time left, and that was a 0."""
    monkeypatch.setattr(solution_runtime, '_next_look', lambda *_: time.monotonic() + pause)
    (path := tmp_path / 'solution.py').write_text(_RIGHT, encoding='utf-8')
    solution = solution_runtime.load_solution(str(path))  # may be at work, so a start counts
    source = Path(solution_runtime._runtime()).read_text(encoding='utf-8')
    late = source.replace(
        '    replies.write(_READY)\n', '    sleep(1)\n    replies.write(_READY)\n'
    )
    (slow := tmp_path / 'slow.py').write_text(late, encoding='utf-8')
    monkeypatch.setattr(solution_runtime, '_runtime', lambda: str(slow))
    monkeypatch.setattr(solution_runtime, '_STARTED', f'import time; time.sleep(1); {_STARTED}')
    left = 0.5 - crowded.put_off()
    monkeypatch.setenv('DEEPGYM_DEADLINE', str(time.time() + left))
    getattr(solution_runtime, way)(str(path))
    assert solution.f() == 1


def test_a_run_that_is_over_between_two_calls_says_what_it_had(
    tmp_path: Path, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = solution_runtime._Clock()
    monkeypatch.setattr(solution_runtime, '_clock', clock)
    (path := tmp_path / 'solution.py').write_text(_RIGHT, encoding='utf-8')
    solution = solution_runtime.load_solution(str(path))
    monkeypatch.setenv('DEEPGYM_STRETCH', '20')
    monkeypatch.setenv('DEEPGYM_BEGAN', str(time.time() - 17))
    monkeypatch.setenv('DEEPGYM_DEADLINE', str(time.time() - 7))
    clock._waited, clock._idle = 1.0, 4.0  # 12 s of its own, two more than its limit
    monkeypatch.setattr(solution_runtime, '_popen', None)  # No script begins any more.

    calls = [solution.f, functools.partial(solution_runtime.run_solution, str(path)), solution.f]
    for call in calls:
        with pytest.raises(solution_runtime.SolutionTimeoutError):
            call()

    said = capfd.readouterr().err
    assert said.count('Time limit: ') == 1  # not again for each call that is left
    had = (
        r'Time limit: the run reached its limit\. The run had 1\d\.\ds and used \d\.\ds of CPU time'
    )
    left_out = r'; it waited [56]\.\ds more for its start and for a CPU, which does not count\.\n'
    assert re.match(had + left_out, said)


def test_a_run_never_used_less_than_no_cpu_time(
    capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = solution_runtime._Clock()
    clock.told = solution_runtime._Usage(0.0, 0.0, 0.0, {})
    monkeypatch.setattr(solution_runtime, '_clock', clock)
    # Its looks took more by the clock of their thread than the system counted for its process.
    solution_runtime._tell('run', 12.0, 5.0, -0.02, by_run=True)
    assert ' and used 0.0s of CPU time; ' in capfd.readouterr().err


def test_a_run_whose_beginning_nobody_noted_ends_without_a_word(
    tmp_path: Path, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(solution_runtime, '_clock', solution_runtime._Clock())
    (path := tmp_path / 'solution.py').write_text(_RIGHT, encoding='utf-8')
    solution = solution_runtime.load_solution(str(path))
    monkeypatch.delenv('DEEPGYM_BEGAN', raising=False)
    monkeypatch.setenv('DEEPGYM_DEADLINE', str(time.time() - 1))
    with pytest.raises(solution_runtime.SolutionTimeoutError):
        solution.f()
    assert 'Time limit' not in capfd.readouterr().err  # which could only say -inf seconds
