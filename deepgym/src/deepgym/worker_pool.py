"""Worker threads that Ctrl-C does not wait for, and waits for their work that it always ends."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import signal
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from queue import Empty, SimpleQueue
from types import TracebackType
from typing import TypeVar

from deepgym.process_groups import Runs, runs_here

T = TypeVar('T')

LOOKS_UP_S = 0.5
"""How long a wait goes on without a look at whether Ctrl-C was pressed. The system may tell any
thread of it, often one that starts a program, and that does not end a wait of the main thread."""

_runs_of: weakref.WeakKeyDictionary[Future, Runs] = weakref.WeakKeyDictionary()
"""Of which pool's :class:`Runs` each future is."""


def as_done(futures: Iterable[Future[T]]) -> Iterator[Future[T]]:
    """Yield each of *futures* once it is done, as ``as_completed`` does. Ctrl-C ends the wait and
    what their pools have at work."""
    waiting, done = list(futures), SimpleQueue()
    for future in waiting:
        future.add_done_callback(done.put)
    for _ in waiting:
        try:
            yield _next(done)
        except KeyboardInterrupt:
            # At once: another one can come on the way out of the pool's block.
            for runs in {_runs_of[future] for future in waiting if future in _runs_of}:
                _end(runs)
            raise


def _next(done: SimpleQueue[T]) -> T:
    while True:
        with contextlib.suppress(Empty):
            return done.get(timeout=LOOKS_UP_S)


def result_of(future: Future[T]) -> T:
    """Return what *future* gives once it is done, or raise its error."""
    return next(as_done([future])).result()


def in_thread(fn: Callable[..., T], /, *args: object) -> T:
    """Return what *fn* gives. It runs in a thread of its own, as with ``asyncio.to_thread``, and
    Ctrl-C ends only the wait for it. The start of a sandbox must not be cut off: the provider may
    have made it, and nobody knows its name."""
    with WorkerPool(1) as pool:
        return result_of(pool.submit(contextvars.copy_context().run, fn, *args))


async def awaited(fn: Callable[..., T], /, *args: object, **kwargs: object) -> T:
    """Return what *fn* gives, as :func:`asyncio.to_thread` does. If the task that awaits it is
    cancelled, as Ctrl-C does, what the thread has at work ends."""
    runs = Runs()

    def call() -> T:
        runs_here.set(runs)
        return fn(*args, **kwargs)

    try:
        return await asyncio.to_thread(call)
    except asyncio.CancelledError:
        _end(runs)
        raise


def _end(runs: Runs) -> None:
    """End what the threads of *runs* have at work."""
    from deepgym.sandboxes import open_now  # It needs this module.

    # Another one in its midst could leave a lock taken, and others would wait for that for ever.
    with ctrl_c_does(nothing):
        open_now.end(runs)


like_ctrl_c: set[signal.Signals] = set()
"""The other signals that end this program as Ctrl-C does. A command has some (see
:func:`deepgym.cli_interrupt.stops_are_ctrl_c`), and a program that uses the library has none."""


@contextlib.contextmanager
def ctrl_c_does(handler: Callable[..., object] | signal.Handlers) -> Iterator[None]:
    """In the block, a Ctrl-C does *handler*, and so does each signal :data:`like_ctrl_c`. A program
    that ignores a Ctrl-C goes on doing so."""
    now = {stop: signal.getsignal(stop) for stop in (signal.SIGINT, *like_ctrl_c)}
    before = {stop: does for stop, does in now.items() if does not in (None, signal.SIG_IGN)}
    try:
        _set(dict.fromkeys(before, handler))
        yield
    finally:
        _set(before)


def _set(handlers: Mapping[signal.Signals, Callable[..., object] | signal.Handlers]) -> None:
    with contextlib.suppress(ValueError):  # only Python's main thread may
        for stop, handler in handlers.items():
            signal.signal(stop, handler)


def nothing(*_: object) -> None:
    """For :func:`ctrl_c_does`. With ``SIG_IGN``, a program that starts meanwhile would ignore every
    Ctrl-C too."""


class WorkerPool(ThreadPoolExecutor):
    """A :class:`ThreadPoolExecutor` whose ``with`` block ends at once on Ctrl-C. Nothing that is
    queued starts any more, and nobody waits for what runs: a local verifier or command is killed,
    a sandbox deleted. A plain one first runs all of it."""

    def __init__(self, max_workers: int) -> None:
        self._runs = Runs()
        super().__init__(max_workers, initializer=runs_here.set, initargs=(self._runs,))
        self._unfinished: set[Future] = set()

    def submit(self, fn: Callable, /, *args: object, **kwargs: object) -> Future:
        future = super().submit(fn, *args, **kwargs)
        _runs_of[future] = self._runs
        self._unfinished.add(future)
        future.add_done_callback(self._unfinished.discard)
        return future

    def map(self, fn: Callable[..., T], *iterables: Iterable) -> list[T]:
        """Return the results in the order of the arguments. After an error no other call starts."""
        futures = [self.submit(fn, *args) for args in zip(*iterables)]
        try:
            return [result_of(future) for future in futures]
        finally:
            for future in futures:
                future.cancel()

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool | None:
        try:
            if not isinstance(error, KeyboardInterrupt):
                for _ in as_done(self._unfinished):
                    pass
                return super().__exit__(kind, error, traceback)
        except KeyboardInterrupt:  # It came while this waited.
            self._leave()
            raise
        self._leave()
        return None

    def _leave(self) -> None:
        try:
            self.shutdown(wait=False, cancel_futures=True)
        finally:
            _end(self._runs)
