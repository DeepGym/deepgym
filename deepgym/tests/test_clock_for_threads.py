"""Threads of a verifier share the run's clock, and so does a signal handler. One may ask it while
another one's solution begins or reports in. Each test does that at the worst moment."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

import pytest

from deepgym import solution_runtime

_A_MOMENT_S = 0.3
"""How long the other thread has, if nothing holds it back."""


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> solution_runtime._Clock:
    """One that has no solution yet."""
    # Under this one nothing of an answer outlives its process.
    monkeypatch.setenv('DEEPGYM_ISOLATION', '{"kind": "none", "no_fork": true}')
    monkeypatch.setattr(solution_runtime, '_clock', clock := solution_runtime._Clock())
    return clock


def _another_thread(does: Callable[[], object]) -> Callable[[], None]:
    """What lets another thread do that, once, and waits a moment for it."""
    thread = threading.Thread(target=does)

    def meanwhile() -> None:
        if thread.ident is None:
            thread.start()
            thread.join(_A_MOMENT_S)

    return meanwhile


def test_one_may_ask_while_the_solution_of_another_reports_in(
    clock: solution_runtime._Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock.starts()
    meter = solution_runtime._Meter(1)
    meanwhile = _another_thread(lambda: clock.started(meter))
    monkeypatch.setattr(solution_runtime, '_reported_elsewhere', meanwhile)
    monkeypatch.setattr(solution_runtime, '_usage', lambda roots, beside: None)
    assert _A_MOMENT_S <= clock.put_off() < 10


def test_one_may_look_who_works_while_the_solution_of_another_begins(
    clock: solution_runtime._Clock,
) -> None:
    class Looked(solution_runtime._Meter):
        @property
        def works(self) -> bool:
            meanwhile()
            return False

        @works.setter
        def works(self, works: bool) -> None: ...

    meanwhile = _another_thread(lambda: solution_runtime._Meter(2))
    Looked(1)
    clock.reported = True
    clock.starts()


@pytest.mark.parametrize(
    'does',
    [
        pytest.param(lambda clock: clock.put_off(), id='asks'),
        pytest.param(lambda clock: clock.started(solution_runtime._Meter(1)), id='reports in'),
    ],
)
def test_a_signal_handler_may_run_one_while_its_own_thread(
    clock: solution_runtime._Clock,
    monkeypatch: pytest.MonkeyPatch,
    does: Callable[[solution_runtime._Clock], object],
) -> None:
    """The run is not put off by what the handler's one works once it has started."""
    worked: list[int] = []

    def interrupted() -> None:
        if not worked:
            worked.append(0)
            clock.started(solution_runtime._Meter(2))
            worked.append(3600)

    clock.starts()
    monkeypatch.setattr(solution_runtime, '_reported_elsewhere', interrupted)
    monkeypatch.setattr(solution_runtime, '_usage', lambda roots, beside: None)
    monkeypatch.setattr(time, 'time', lambda real=time.time: real() + sum(worked))
    does(clock)
    assert worked and clock.put_off() < 3600
