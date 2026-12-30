"""Worker threads that Ctrl-C does not wait for, and waits for their work that it always ends."""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from queue import Empty, SimpleQueue
from types import TracebackType
from typing import TypeVar

from deepgym.process_groups import Runs, runs_here

T = TypeVar('T')

LOOKS_UP_S = 0.5
"""How long a wait goes on without a look at whether Ctrl-C was pressed. The system may tell any
thread of it, often one that starts a program, and that does not end a wait of the main thread."""


def as_done(futures: Iterable[Future[T]]) -> Iterator[Future[T]]:
    """Yield each of *futures* once it is done, as ``as_completed`` does."""
    waiting, done = list(futures), SimpleQueue()
    for future in waiting:
        future.add_done_callback(done.put)
    for _ in waiting:
        yield _next(done)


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


class WorkerPool(ThreadPoolExecutor):
    """A :class:`ThreadPoolExecutor` whose ``with`` block ends at once on Ctrl-C. Nothing that is
    queued starts any more, and nobody waits for what runs. A local verifier or command is killed. A
    plain one first runs all of it."""

    def __init__(self, max_workers: int) -> None:
        self._runs = Runs()
        super().__init__(max_workers, initializer=runs_here.set, initargs=(self._runs,))
        self._unfinished: set[Future] = set()

    def submit(self, fn: Callable, /, *args: object, **kwargs: object) -> Future:
        future = super().submit(fn, *args, **kwargs)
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
        self.shutdown(wait=False, cancel_futures=True)
        self._runs.end()
