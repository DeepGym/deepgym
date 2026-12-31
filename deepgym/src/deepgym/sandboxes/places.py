"""The line for a place at E2B. An account runs only so many sandboxes at once, and E2B refuses one
more with HTTP 429. The first in line asks again when one of ours has ended, or after a pause, since
others' end too. :mod:`deepgym.who_waits` says who stands in it."""

from __future__ import annotations

import logging
import os
import re
import threading
import time
import weakref
from collections.abc import Callable
from contextlib import suppress

from deepgym import who_waits
from deepgym.answer_clock import SLOW_S, left, making_a_sandbox
from deepgym.exceptions import SandboxError, SandboxUnreachableError
from deepgym.sandboxes import open_now
from deepgym.sandboxes.protocol import Sandbox
from deepgym.solution_runtime import lock_over_forks
from deepgym.who_waits import Turn
from deepgym.worker_pool import LOOKS_UP_S

logger = logging.getLogger(__name__)

# E2B's words for a full account, with how many places it has. A 429 without them is for too many
# requests in one second.
_FULL = re.compile(r'maximum number of concurrent .*?\((\d+)\)')
# The pause in seconds after each of the two. Each time it is asked, E2B's client asks four times
# within a second, or when E2B tells it to (Retry-After).
_FULL_S, _RATE_S = 3.0, 1.0
# How long a run waits while no other one of this process has a place that will get free.
_HOPELESS_S = 600

_NOT_YOURS = (
    'DeepGym waits for a place only with a sandbox that it deletes itself, and never in the code '
    'of an agent. To play more episodes than E2B allows at once, call dg.run_episode in the '
    'threads of a pool.'
)
_COULD_WAIT = (
    'This process has a session of your own code open, or an episode. That could be waiting for '
    'this run, so DeepGym does not wait for a place. Have fewer open at once.'
)
_FEWER = 'To start fewer at once, lower max_parallel, --max-parallel or --concurrency.'


def _is_refusal(exc: SandboxUnreachableError) -> bool:
    return getattr(exc.__cause__, 'status_code', None) == 429


def _because(refusal: SandboxUnreachableError, why: str) -> SandboxUnreachableError:
    error = SandboxUnreachableError(f'{str(refusal).rstrip(".")}. {why}')
    error.__cause__ = refusal.__cause__
    return error


class Places:
    """The account's places for sandboxes, as far as this process knows them."""

    def __init__(self) -> None:
        self._changed = threading.Condition(lock_over_forks())
        self._start_over()
        if hasattr(os, 'register_at_fork'):  # A child has none of the threads that wait.
            os.register_at_fork(after_in_child=self._start_over)

    def _start_over(self) -> None:
        self._open: weakref.WeakKeyDictionary[Sandbox, Turn | None] = weakref.WeakKeyDictionary()
        """Those that have a place, each with the turn of its run, or None for the caller's own."""
        self._line: list[Turn] = []
        self._refusal: SandboxUnreachableError | None = None  # the last one
        self._said = False  # that the account is full
        self._pause = self._next = 0.0  # none until E2B refuses one
        self._freed = 0  # for how many places that got free since then nobody has asked

    def take(self, ask: Callable[[], Sandbox]) -> Sandbox:
        """Return the sandbox that *ask* starts, once E2B has a place for it if that waits.

        Raises:
            SandboxUnreachableError: E2B's refusal, if it does not wait or no place is likely to
                get free.
            SandboxError: If Ctrl-C ends the wait, or nobody wants the run's grade any more.
        """
        turn, sandbox = who_waits.turn.get(), None
        if turn is None or not turn.waits:
            return self._take_at_once(ask, turn)
        try:
            while sandbox is None:
                self._wait(turn)
                try:
                    sandbox = ask()
                except SandboxUnreachableError as exc:
                    if not _is_refusal(exc):
                        raise
                    self._refused(turn, exc)
        finally:
            self._leave(turn, sandbox)
        return sandbox

    def _take_at_once(self, ask: Callable[[], Sandbox], turn: Turn | None) -> Sandbox:
        try:
            sandbox = ask()
        except SandboxUnreachableError as exc:
            if _is_refusal(exc):
                raise _because(exc, _NOT_YOURS)
            raise
        with self._changed:
            self._open[sandbox] = turn
        return sandbox

    def ended(self, sandbox: Sandbox) -> None:
        """Note that *sandbox* has no place any more."""
        with self._changed:
            if sandbox in self._open:
                del self._open[sandbox]
                self._freed += 1
                self._changed.notify_all()

    def _wait(self, turn: Turn) -> None:
        """Return once *turn* is to ask E2B."""
        with self._changed:
            if turn not in self._line:
                turn.asks, turn.hoped = False, time.monotonic()
                self._line.append(turn)
                self._line.sort(key=lambda each: each.make_room is None)
            if self._comes(turn):
                return
        if turn.make_room:
            with suppress(SandboxError):  # Its owner tries that again.
                turn.make_room()
        with making_a_sandbox(), self._changed:
            while not self._comes(turn):
                self._check_hope(turn)
                self._changed.wait(LOOKS_UP_S)
                open_now.check_not_interrupted()
                if left() < -SLOW_S:
                    raise SandboxError('No place at E2B got free by the deadline of this run')

    def _comes(self, turn: Turn) -> bool:
        """Whether *turn* asks now: it is the first in line, and there may be a place."""
        now = time.monotonic()
        if next(each for each in self._line if not each.asks) is not turn:
            return False
        if self._freed:
            self._freed -= 1
        elif now >= self._next:
            self._next = now + self._pause
        else:
            return False
        turn.asks = True
        return True

    def _refused(self, turn: Turn, refusal: SandboxUnreachableError) -> None:
        full = _FULL.search(str(refusal))
        with self._changed:
            if not self._pause:
                self._freed = 0  # What ended before that left no place.
            self._pause = _FULL_S if full else _RATE_S
            self._next = time.monotonic() + self._pause
            self._refusal, turn.asks = refusal, False
            if says := full and not self._said:
                self._said = True
        if says:
            logger.warning(
                'The E2B account is full: it runs at most %s sandboxes at once. DeepGym starts the '
                'next ones as others end. %s', full[1], _FEWER,
            )  # fmt: skip

    def _leave(self, turn: Turn, sandbox: Sandbox | None) -> None:
        with self._changed:
            if turn in self._line:
                self._line.remove(turn)
            if sandbox is None:
                self._freed += turn.asks  # The next one asks in its place.
            else:
                self._open[sandbox] = turn
                self._pause /= 2  # There may be more than this one place.
            if not self._line:
                self._pause = self._next = 0.0

    def _check_hope(self, turn: Turn) -> None:
        """Raise E2B's refusal if no place is likely to get free for *turn*."""
        if self._open and all(turn.counts_on(other) for other in self._open.values()):
            turn.hoped = time.monotonic()
        elif self._open and not turn.make_room:
            raise _because(self._refusal, _COULD_WAIT)
        elif time.monotonic() - turn.hoped >= _HOPELESS_S:
            why = f'No place got free in {_HOPELESS_S // 60} minutes. {_FEWER}'
            raise _because(self._refusal, why)


E2B_SANDBOXES = Places()
