"""The line for a place at E2B. An account runs only so many sandboxes at once, and builds only so
many images. E2B refuses one more with HTTP 429. The first in line asks again when one of ours has
ended, or after a pause, since others' end too. :mod:`deepgym.who_waits` says who waits for a
sandbox. Every build does, since each ends by itself."""

from __future__ import annotations

import logging
import os
import re
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from typing import TypeVar

from deepgym import who_waits
from deepgym.answer_clock import SLOW_S, left, making_a_sandbox
from deepgym.exceptions import SandboxError, SandboxUnreachableError
from deepgym.sandboxes import open_now
from deepgym.sandboxes.protocol import Sandbox
from deepgym.solution_runtime import lock_over_forks
from deepgym.who_waits import ASYNCIO, NOBODY, Turn
from deepgym.worker_pool import LOOKS_UP_S

logger = logging.getLogger(__name__)

_T = TypeVar('_T')

# E2B's words for a full account, with how many places it has. A 429 without them is for too many
# requests in one second.
_FULL = re.compile(r'maximum number of concurrent .*?\((\d+)\)')
# The pause in seconds after each of the two. Each time it is asked, E2B's client asks four times
# within a second, or when E2B tells it to (Retry-After).
_FULL_S, _RATE_S = 3.0, 1.0
# How long a run waits while no other one of this process has a place that will get free.
_HOPELESS_S = 600
# How long all wait while nothing happens in the sandboxes of this process, since ten agents can all
# think for more than ten minutes at once, and how long those without an agent do beside episodes,
# or a rollout that has one sandbox of two.
_SILENT_S, _BESIDE_S = 1800, 60

_NOT_YOURS = (
    'DeepGym waits for a place only with a sandbox that it deletes itself, never in the code of an '
    'agent, and in a rollout only with the first one. To play more episodes than E2B allows at '
    'once, call dg.run_episode in the threads of a pool that nothing else uses.'
)
_COULD_WAIT = (
    'This process has a session of your own code open, or a rollout of verl. That could be waiting '
    'for this run, so DeepGym does not wait for a place. Have fewer open at once.'
)
_FEWER = 'To start fewer at once, lower max_parallel, --max-parallel or --concurrency.'
_AN_AGENT = 'The agent of an episode could be waiting for this run. Have fewer open at once.'
_TWO_AT_ONCE = 'Its rollout has one that others could be waiting for. Have fewer open at once.'
_NO_THREAD = f'What plays there may need a thread in which a run waits. {_FEWER}'


def _is_refusal(exc: SandboxUnreachableError) -> bool:
    return getattr(exc.__cause__, 'status_code', None) == 429


def _because(refusal: SandboxUnreachableError, why: str) -> SandboxUnreachableError:
    error = SandboxUnreachableError(f'{str(refusal).rstrip(".")}. {why}')
    error.__cause__ = refusal.__cause__
    return error


def _order(turn: Turn) -> tuple[bool, float]:
    """Runs that have begun go first, then who came first. One without an agent is over soon, so it
    goes before the episodes, but for one that came ten minutes before it. Else those could wait
    for ever while more and more runs come."""
    return turn.make_room is None, turn.came - (_HOPELESS_S if turn.player == NOBODY else 0)


class Places:
    """An account's places, as far as this process knows them. *does* and *things* say what for, as
    in 'runs' and 'sandboxes'."""

    def __init__(self, does: str, things: str) -> None:
        self._does, self._things = does, things
        self._changed = threading.Condition(lock_over_forks())
        self._start_over()
        if hasattr(os, 'register_at_fork'):  # A child has none of the threads that wait.
            os.register_at_fork(after_in_child=self._start_over)

    def _start_over(self) -> None:
        self._open: weakref.WeakKeyDictionary[Sandbox | Turn, Turn | None]
        self._open = weakref.WeakKeyDictionary()
        """Those that have a place, each with the turn of its run, or None for the caller's own. A
        build is known by its turn."""
        self._line: list[Turn] = []
        self._refusal: SandboxUnreachableError | None = None  # the last one
        self._said = False  # that the account is full
        self._pause = self._next = 0.0  # none until E2B refuses one
        self._freed = 0  # for how many places that got free since then nobody has asked
        self._at_work: set[object] = set()  # one for each command that runs in ours
        self._ended = 0.0  # when the last of ours ended
        self._unstarted = 0.0  # since when E2B has started no build of ours that had a place
        self._moved = 0.0  # when that was, or a sandbox of ours started or did something

    def take(self, ask: Callable[[], Sandbox]) -> Sandbox:
        """Return the sandbox that *ask* starts, once E2B has a place for it if that waits.

        Raises:
            SandboxUnreachableError: E2B's refusal, if it does not wait or no place is likely to
                get free.
            SandboxError: If Ctrl-C ends the wait, or nobody wants the run's grade any more.
        """
        turn, sandbox = who_waits.turn.get(), None
        if turn is None or not turn.waits:
            return self._take_at_once(ask, turn, _NOT_YOURS)
        with self._changed:
            has_one, awaited = self._has_one(turn), self._awaited(turn)
        if has_one or awaited:
            return self._take_at_once(ask, turn, _NOT_YOURS if has_one else _COULD_WAIT)
        try:
            sandbox = self._when_free(turn, ask)
        finally:
            self._leave(turn, sandbox)
        return sandbox

    def build(self, run: Callable[[Callable[[], None]], _T], since: float) -> _T:
        """Return what *run* gives, which builds an image, once E2B has a place for that. It calls
        what it is given as soon as it has the place, and gives that back at its end. The wait
        counts from *since*, on ``time.monotonic()``'s clock, or from when the last build here ended
        if that is later. Raises the same as :meth:`take`."""
        turn = Turn(NOBODY, None, hoped=max(since, self._ended))

        def build() -> _T:
            with self.at_work():  # It can take longer than all wait in a silence.
                return run(lambda: self._leave(turn, turn))

        try:
            return self._when_free(turn, build)
        finally:
            self.ended(turn)
            self._leave(turn, None)

    def _when_free(self, turn: Turn, ask: Callable[[], _T]) -> _T:
        """Return what *ask* gives, and let *turn* wait each time that E2B refuses it."""
        while True:
            self._wait(turn)
            try:
                return ask()
            except SandboxUnreachableError as exc:
                if not _is_refusal(exc):
                    raise
                self._refused(turn, exc)

    def _awaited(self, turn: Turn) -> bool:
        """Whether the caller's own session or a rollout of verl's could be waiting for *turn*."""
        return not turn.make_room and any(
            other is None or (other.player == ASYNCIO and not turn.counts_on(other))
            for other in self._open.values()
        )

    def _has_one(self, turn: Turn) -> bool:
        """Whether the rollout of *turn* has a place, for which others could be waiting."""
        return turn.rollout is not None and any(
            other is not None and other.rollout is turn.rollout for other in self._open.values()
        )

    def _take_at_once(self, ask: Callable[[], Sandbox], turn: Turn | None, why: str) -> Sandbox:
        try:
            sandbox = ask()
        except SandboxUnreachableError as exc:
            if _is_refusal(exc):
                raise _because(exc, why)
            raise
        with self._changed:
            self._open[sandbox], self._moved = turn, time.monotonic()
        return sandbox

    @contextmanager
    def at_work(self) -> Iterator[None]:
        """In the block, a command runs in a sandbox of this process, or a file goes there."""
        command = object()
        try:
            self._at_work.add(command)
            yield
        finally:
            self._at_work.discard(command)
            self._moved = time.monotonic()

    def ended(self, sandbox: Sandbox | Turn) -> None:
        """Note that *sandbox*, or the build with this turn, has no place any more."""
        with self._changed:
            if sandbox in self._open:
                del self._open[sandbox]
                self._freed += 1
                self._ended = self._moved = time.monotonic()
                self._unstarted = 0.0
                self._changed.notify_all()

    def _wait(self, turn: Turn) -> None:
        """Return once *turn* is to ask E2B."""
        with self._changed:
            if turn not in self._line:
                now = time.monotonic()
                turn.came, turn.hoped = turn.came or now, turn.hoped or now
                self._line.append(turn)
                self._line.sort(key=_order)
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
            now = time.monotonic()
            self._next = now + self._pause
            self._refusal, turn.asks = refusal, False
            if turn in self._open:  # E2B doesn't start this build, and keeps its place for it.
                del self._open[turn]
                turn.hoped = self._unstarted = self._unstarted or now
            if says := full and not self._said:
                self._said = True
        if says:
            logger.warning(
                'The E2B account is full: it %s at most %s %s at once. DeepGym starts the '
                'next ones as others end. %s', self._does, full[1], self._things, _FEWER,
            )  # fmt: skip

    def _leave(self, turn: Turn, sandbox: Sandbox | Turn | None) -> None:
        with self._changed:
            if turn in self._line:
                self._line.remove(turn)
            if sandbox is None:
                self._freed += turn.asks  # The next one asks in its place.
            else:
                self._open[sandbox], self._moved = turn, time.monotonic()
                self._pause /= 2  # There may be more than this one place.
            turn.asks, turn.hoped = False, 0.0
            if not self._line:
                self._pause = self._next = 0.0

    def _check_hope(self, turn: Turn) -> None:
        """Raise E2B's refusal if no place is likely to get free for *turn*."""
        if self._awaited(turn):
            raise _because(self._refusal, _COULD_WAIT)
        now, doubts = time.monotonic(), not all(map(turn.counts_on, self._open.values()))
        if not self._open or (doubts and turn.make_room):
            since, limit_s = turn.hoped, _HOPELESS_S
            why = f'No place got free in {limit_s // 60} minutes. {_FEWER}'
        else:
            # Not since *turn* came: else each run that gets a thread later waits as long once more.
            turn.hoped, since = now, now if self._at_work else self._moved
            limit_s, who = (_BESIDE_S, _AN_AGENT) if doubts else (_SILENT_S, _NO_THREAD)
            if self._has_one(turn):  # Its rollout opened two at once, and got one so far.
                limit_s, who = _BESIDE_S, _TWO_AT_ONCE
            why = f"Nothing happened in this process's sandboxes for {limit_s // 60} min. {who}"
        if now - since >= limit_s:
            if self._has_one(turn):
                self._moved = now  # Its rollout ends, and with that place the others go on.
            raise _because(self._refusal, why)


E2B_SANDBOXES = Places('runs', 'sandboxes')
E2B_BUILDS = Places('builds', 'images')
