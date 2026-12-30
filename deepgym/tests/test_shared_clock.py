"""One run may have several processes of its verifier, each with a clock of its own. They tell each
other for how long the run was put off, so that one that begins late does not find it over. A whole
run of that kind is in ``test_time_limits.py``."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

import pytest

from deepgym import solution_runtime

Process = Callable[[int], solution_runtime._Clock]
Wait = Callable[[solution_runtime._Clock, float], None]


@pytest.fixture
def process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Process:
    """Goes on as the process of that number, which begins with a new clock."""
    clocks: dict[int, solution_runtime._Clock] = {}

    def go_on(pid: int) -> solution_runtime._Clock:
        monkeypatch.setattr('os.getpid', lambda: pid)
        clock = clocks.setdefault(pid, solution_runtime._Clock())
        monkeypatch.setattr(solution_runtime, '_clock', clock)
        return clock

    monkeypatch.setattr(solution_runtime, '_judge_waited', lambda: 0.0)
    monkeypatch.setattr(solution_runtime, '_solutions', lambda roots: None)
    monkeypatch.setenv('DEEPGYM_NOTES', str(tmp_path))
    monkeypatch.setenv('DEEPGYM_BEGAN', '100.0')
    monkeypatch.setenv('DEEPGYM_STRETCH', '20')
    return go_on


@pytest.fixture
def wait(monkeypatch: pytest.MonkeyPatch) -> Wait:
    """Has the solution of this process wait for a CPU that others use, until a look finds it."""
    used = 0.0

    def tell(roots: Iterable[int], beside: Iterable[int]) -> solution_runtime._Usage:
        return solution_runtime._Usage(used, 0.0, used, {})

    def wait(clock: solution_runtime._Clock, seconds: float) -> None:
        nonlocal used
        used += seconds
        clock.wait.add(seconds)
        clock.look(at_once=True)

    monkeypatch.setattr(solution_runtime, '_usage', tell)
    return wait


def _begin(clock: solution_runtime._Clock) -> None:
    """Have a solution of this process report in."""
    clock.starts()
    clock.started(solution_runtime._Meter(7))


def _about(seconds: float) -> object:
    return pytest.approx(seconds, abs=0.2)  # A start takes a moment here.


def test_a_later_process_goes_on_from_there(process: Process, wait: Wait) -> None:
    _begin(first := process(1))
    wait(first, 3)
    second = process(2)
    second.starts()
    assert second.put_off() == _about(3)  # so its start has the time that is left
    second.started(solution_runtime._Meter(8))
    wait(second, 2)
    third = process(3)
    third.look(at_once=True)  # It has read the answer, and asks whether the run is over.
    assert (second.put_off(), third.put_off()) == (_about(5), _about(5))


def test_one_that_has_rested_goes_on_from_there(process: Process, wait: Wait) -> None:
    _begin(first := process(1))
    wait(first, 1)
    _begin(second := process(2))
    wait(second, 3)
    process(1)
    assert first.put_off() == _about(1)
    first.look(at_once=True)
    assert first.put_off() == _about(4)
    wait(first, 2)
    assert first.put_off() == _about(6)


def test_what_two_wait_at_the_same_time_counts_once(process: Process, wait: Wait) -> None:
    _begin(first := process(1))
    _begin(second := process(2))
    for _ in range(3):
        wait(process(1), 1)
        wait(process(2), 1)
    assert (first.put_off(), second.put_off()) == (_about(3), _about(3))


def test_a_look_may_find_a_bit_less_than_the_one_before(process: Process, wait: Wait) -> None:
    """What other programs have used is told in steps. No clock goes on from its own note then, and
    the others still learn the most that it had counted."""
    _begin(first := process(1))
    wait(first, 3)
    for step in (-1, 1) * 3:
        first.wait.others += step
        first.look(at_once=True)
    assert first.put_off() == _about(3)
    first.wait.others -= 1
    first.look(at_once=True)
    (second := process(2)).starts()
    assert second.put_off() == _about(3)


def test_no_more_than_the_stretch_is_told_or_believed(
    process: Process, wait: Wait, tmp_path: Path
) -> None:
    _begin(first := process(1))
    wait(first, 90)
    [note] = tmp_path.glob('.put-off-*')
    assert note.stat().st_size == 20_000
    note.write_bytes(bytes(90_000))
    (second := process(2)).starts()
    assert second.put_off() == 20


def test_the_next_run_in_that_folder_begins_anew(
    process: Process, wait: Wait, monkeypatch: pytest.MonkeyPatch
) -> None:
    _begin(first := process(1))
    wait(first, 3)
    monkeypatch.setenv('DEEPGYM_BEGAN', '200.0')
    (next_run := process(2)).starts()
    assert next_run.put_off() == _about(0)


def test_where_limits_go_by_the_clock_nobody_tells_anything(
    process: Process, wait: Wait, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('DEEPGYM_STRETCH', '0')
    _begin(first := process(1))
    wait(first, 3)
    assert not [*tmp_path.glob('.put-off-*')]
