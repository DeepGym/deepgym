"""The clock of the tests with the stand-in E2B SDK. It goes on only while everything that runs
waits for it, and then at once. So however long a busy machine takes for some work, that takes no
time here, and ten minutes of waiting are over in no time either."""

from __future__ import annotations

import contextlib
import heapq
import itertools
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import ALL_COMPLETED, FIRST_COMPLETED, Future, wait

_BEGUN = 1000.0
_NEVER = 3600
"""No test waits so long, in seconds of its clock."""
_LATE = 1e-6
"""How late the clock wakes a thread. One that kept time to the last digit would let `0.8 seconds
have passed` fail on how a float is rounded."""
STUCK_S = 300
"""No machine is so busy that a step between two waits takes so long, in its own seconds."""


class _TestIsOverError(BaseException):
    """What a thread that still waits then ends with."""


class _Waiter:
    """A thread that waits: *parked* while it does, until something wakes it."""

    def __init__(self) -> None:
        self.woken, self.parked = threading.Event(), False


class Clock:
    """Takes the place of ``time``, ``threading`` and ``concurrent.futures.wait`` in a module.

    What runs are the thread that made the clock and those of :meth:`Thread`. Each is at work but
    while it waits by a method of the clock's. In another way it must not wait for one of them: the
    clock stands still then, and the test fails after :data:`STUCK_S`. They are woken one at a time,
    in the order in which they are due.
    """

    def __init__(self) -> None:
        self._now, self._working, self._closed = _BEGUN, 1, False
        self._due: list[tuple[float, int, _Waiter]] = []
        self._order, self._lock = itertools.count(), threading.Lock()

    def monotonic(self) -> float:
        return self._now

    def sleep(self, seconds: float) -> None:
        self._wait(_Waiter(), seconds)

    def wait(
        self,
        futures: Iterable[Future],
        timeout: float = 2 * _NEVER,
        return_when: str = ALL_COMPLETED,
    ) -> tuple[set[Future], set[Future]]:
        futures, waiter = tuple(futures), _Waiter()
        enough = any if return_when == FIRST_COMPLETED else all

        def one_is_done(_: Future) -> None:
            if enough(future.done() for future in futures):
                self._wake(waiter)

        for future in futures:
            future.add_done_callback(one_is_done)
        self._wait(waiter, timeout)
        return wait(futures, 0, return_when)

    def Thread(self, target: Callable[[], object], daemon: bool = True) -> threading.Thread:  # noqa: N802
        """A thread that is at work from its start on, and until its end."""
        clock = self

        class AtWork(threading.Thread):
            def start(self) -> None:
                with clock._lock:
                    clock._working += 1
                super().start()

            def run(self) -> None:
                try:
                    with contextlib.suppress(_TestIsOverError):
                        target()
                finally:
                    clock._rest()

        return AtWork(daemon=daemon)

    def Timer(self, seconds: float, call: Callable[[], object]) -> threading.Thread:  # noqa: N802
        """A thread that makes *call* once *seconds* are over, unless it is cancelled before."""
        cancelled: Future[None] = Future()

        def run() -> None:
            if not self.wait((cancelled,), seconds).done:
                call()

        timer = self.Thread(run, daemon=False)
        timer.cancel = lambda: cancelled.set_result(None)
        return timer

    Event = threading.Event
    """For what is only set and looked at."""

    def close(self) -> None:
        """The test is over: the threads that still wait end."""
        with self._lock:
            self._closed = True
            for _, _, waiter in self._due:
                waiter.woken.set()

    def _wait(self, waiter: _Waiter, seconds: float) -> None:
        with self._lock:
            if self._closed:
                raise _TestIsOverError
            if waiter.woken.is_set():
                return
            waiter.parked = True
            heapq.heappush(self._due, (self._now + seconds, next(self._order), waiter))
        self._rest()
        if not waiter.woken.wait(STUCK_S):
            self._wake(waiter)
            raise AssertionError('the clock stands still: a thread waits, but not by the clock')
        if self._closed:
            raise _TestIsOverError
        if self._now > _BEGUN + _NEVER:
            raise AssertionError('it waits for something that never comes')

    def _rest(self) -> None:
        """One less is at work. If none is any more, it gets late enough for whoever is due next."""
        with self._lock:
            self._working -= 1
            while not self._working and self._due:
                until, _, waiter = heapq.heappop(self._due)
                if not waiter.woken.is_set():
                    self._now = max(self._now, until) + _LATE
                    self._set_to_work(waiter)

    def _wake(self, waiter: _Waiter) -> None:
        with self._lock:
            if not waiter.woken.is_set():
                self._set_to_work(waiter)

    def _set_to_work(self, waiter: _Waiter) -> None:
        self._working += waiter.parked
        waiter.woken.set()


class _Time:
    """``time`` for the tests themselves: :attr:`clock` is that of the one that runs."""

    clock: Clock

    def monotonic(self) -> float:
        return self.clock.monotonic()

    def sleep(self, seconds: float) -> None:
        self.clock.sleep(seconds)


time = _Time()
