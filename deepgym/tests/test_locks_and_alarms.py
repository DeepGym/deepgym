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

_each_lock = pytest.mark.parametrize(
    'make', [runtime.lock_over_forks, lambda: runtime._Turns()._inside]
)


@pytest.mark.skipif(sys.platform == 'win32', reason='no alarm there')
@pytest.mark.usefixtures('no_garbage_collection')
@_each_lock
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


@pytest.mark.skipif(
    not hasattr(threading.RLock(), '_recursion_count'),
    reason='no RLock says there how often it is held',
)
@pytest.mark.parametrize('got', [True, False], ids=['just after it got it', 'just before'])
@pytest.mark.parametrize('held', [0, 2])
def test_on_python_314_a_thread_gives_back_only_what_it_has_just_got(
    monkeypatch: pytest.MonkeyPatch, got: bool, held: int
) -> None:
    """The class for 3.14 on any Python: here ``acquire`` itself raises, as the alarm does there."""
    lock = runtime._LockOn314()
    for _ in range(held):
        lock.acquire()

    def cut_off(lock: threading.RLock) -> bool:
        if got:
            super(runtime._LockOn314, lock).acquire()
        raise SystemExit

    monkeypatch.setattr(runtime._LockOn314, 'acquire', cut_off)
    with pytest.raises(SystemExit), lock:
        pass

    assert lock._recursion_count() == held


@_each_lock
def test_on_python_314_each_lock_is_one_of_that_class(
    monkeypatch: pytest.MonkeyPatch, make: Callable[[], threading.RLock]
) -> None:
    monkeypatch.setattr(runtime, '_RLock', runtime._LockOn314)
    assert isinstance(make(), runtime._LockOn314)
