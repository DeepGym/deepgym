"""Whether the answer that a run grades may be why the run still goes. A caller with a deadline of
its own asks that, such as OpenRLHF's endpoint. The run tells a clock in its own thread when the
command that runs the answer starts, when a sandbox is made after that, and what the grade is."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from deepgym.models import RunResult
    from deepgym.sandbox import ExecutionResult

_Grade = TypeVar('_Grade', 'ExecutionResult', 'RunResult')

SLOW_S = 20.0
"""A run that loses more time than this to anything but its answer may be late because of that. The
slowest of 960 sandboxes that were measured on E2B came after 18.7 s."""


@dataclass
class Making:
    """When making a sandbox began and ended, and when it proved to be late through the answer."""

    began: float
    ended: float = math.inf
    proved: float = math.inf


class AnswerClock:
    """The clock of one run. It takes the answer's grade only if the first one is *final*: a class
    of the caller's own may change a grade, or go on after it. The caller wants it by *deadline*,
    on ``time.monotonic()``'s clock."""

    def __init__(self, final: bool = True, deadline: float = math.inf) -> None:
        self._final = final
        self.deadline = deadline
        self._started = self._graded = math.inf
        self._grade: ExecutionResult | RunResult | None = None
        self._made: list[Making] = []

    def start(self) -> None:
        """Note that the command that runs the answer starts now."""
        self._started = min(self._started, time.monotonic())

    def may_be_why(self, now: float, given_s: float) -> bool:
        """Whether the answer may be why the run is not graded at *now*, on ``time.monotonic()``'s
        clock, *given_s* after it was asked for: whether the answer had all of that to itself but
        :data:`SLOW_S`. Its own time is the time since its command started, less what making
        fresh sandboxes took since."""
        made_s = sum(
            max(0.0, min(each.ended, now) - max(each.began, self._started))
            for each in self._made
            if each.proved > now
        )
        own_s = now - self._started - made_s
        return own_s >= given_s - SLOW_S

    def grade(self, now: float) -> ExecutionResult | RunResult | None:
        """The answer's grade, if it was there by *now*, however long the run cleans up."""
        return self._grade if self._graded <= now else None


# The clock of the run that goes on in this context, if someone watches it.
_clock: ContextVar[AnswerClock | None] = ContextVar('_clock', default=None)


@contextmanager
def clocked(clock: AnswerClock) -> Iterator[None]:
    """In the block, in this thread, a run tells *clock* about its answer."""
    token = _clock.set(clock)
    try:
        yield
    finally:
        _clock.reset(token)


def left() -> float:
    """Seconds until the caller of the run in this context wants its grade, less :data:`SLOW_S` for
    all but the answer."""
    clock = _clock.get()
    return clock.deadline - time.monotonic() - SLOW_S if clock else math.inf


def answer_next(sandbox: object = None) -> None:
    """Say that the next command, in *sandbox* or on this machine, runs the answer. E2B can take
    minutes to start it, so its sandbox says when."""
    if clock := _clock.get():
        # Asked of the class: a caller's wrapper may pass on any attribute.
        if hasattr(type(sandbox), 'on_start'):
            sandbox.on_start = clock.start
        else:
            clock.start()


@contextmanager
def making_a_sandbox(works: Callable[[], bool] | None = None) -> Iterator[None]:
    """In the block, a sandbox is made, which is not the answer's time. One in another counts
    once.

    One that boots from the answer's own machine may be late through the answer. For that, *works*
    says whether a plain one is made and runs a command. It is asked beside the block, early
    enough to know that before this one is late. If the plain one comes in time, this time is the
    answer's.
    """
    making, clock = Making(time.monotonic()), _clock.get()
    if clock and not (clock._made and clock._made[-1].ended == math.inf):
        clock._made.append(making)

    def compare() -> None:
        asked = time.monotonic()
        if works() and time.monotonic() - asked <= SLOW_S:
            making.proved = time.monotonic()

    comparison = threading.Timer(SLOW_S / 2, compare)
    comparison.daemon = True
    if clock and works:
        with suppress(RuntimeError):  # no thread is left on this machine: it is not compared
            comparison.start()
    try:
        yield
    finally:
        comparison.cancel()
        making.ended = time.monotonic()


def answer_graded(grade: _Grade) -> _Grade:
    """Give the answer's *grade*, or the result of the whole run, and return it, before the run
    cleans up, which may take long."""
    if (clock := _clock.get()) and clock._final:
        clock._grade, clock._graded = grade, time.monotonic()
    return grade
