"""An alarm of the verifier may raise at any moment, also just as its thread gets a lock that
another one had. The lock is free then, so nobody waits for it forever."""

from __future__ import annotations

import contextlib
import signal
import sys
import threading
import time
from collections.abc import Callable

import pytest

from deepgym import solution_runtime as runtime


@pytest.mark.skipif(sys.platform == 'win32', reason='no alarm there')
@pytest.mark.parametrize('make', [runtime.lock_over_forks, lambda: runtime._Turns()._inside])
def test_a_thread_that_is_cut_off_as_it_gets_a_lock_does_not_keep_it(
    make: Callable[[], threading.RLock],
) -> None:
    lock = make()

    def hold() -> None:
        with lock:
            both.wait()
            time.sleep(0.002)  # The main thread waits for the lock by then.
        signal.raise_signal(signal.SIGALRM)

    def rings(signum: int, frame: object) -> None:
        raise TimeoutError

    before = signal.signal(signal.SIGALRM, rings)
    try:
        for _ in range(20):
            both = threading.Barrier(2)
            other = threading.Thread(target=hold)
            other.start()
            with contextlib.suppress(TimeoutError):
                both.wait()
                with lock:
                    pass
                while True:  # It may also come a little later.
                    time.sleep(0.001)
            other.join()
            assert not lock._is_owned()
    finally:
        signal.signal(signal.SIGALRM, before)
