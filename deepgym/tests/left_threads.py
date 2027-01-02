"""The threads that a test leaves must not reach into the next one, or end pytest after Ctrl-C."""

import signal
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from time import monotonic, sleep

import pytest

from deepgym.sandboxes import open_now, places
from deepgym.worker_pool import WorkerPool

_wait_s = 60
_begun: list[threading.Thread] = []


def begun(work: Callable[[], object]) -> Future:
    """What *work* gives, which goes on in a thread. If the test ends first, its wait for a place
    at E2B ends too. The thread is no pool's: Ctrl-C has to end that wait as well, and Python does
    not wait for it at its own end."""
    future = Future()

    def run() -> None:
        try:
            future.set_result(work())
        except Exception as exc:
            future.set_exception(exc)

    _begun.append(thread := threading.Thread(target=run, daemon=True))
    thread.start()
    return future


def _in_time(is_so: Callable[[], bool]) -> bool:
    """Whether something *is_so* within a minute. Once one has passed in vain, a second has to do:
    a fault that many tests meet must not cost each of them a minute."""
    global _wait_s
    end = monotonic() + _wait_s
    while not is_so():
        if monotonic() > end:
            _wait_s = 1
            return False
        sleep(0.01)
    return True


@pytest.fixture
def heeds_ctrl_c(no_garbage_collection: None) -> Iterator[None]:
    """A program that was started in the background ignores it, and pytest can be one."""
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, before)


@pytest.fixture(autouse=True)
def none_is_open(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Another test may have left stand-ins for sandboxes that were never open. One that a test
    leaves while it starts would be there in the next test."""
    monkeypatch.setattr(open_now, '_open', type(open_now._open)())
    yield
    if not _in_time(lambda: not open_now._starting):
        open_now._starting.clear()
        pytest.fail('This test left a sandbox that is still starting.')


@pytest.fixture(autouse=True)
def what_a_test_left_ends_with_it(
    none_is_open: None, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """It would go on in the next test, and call what that one has replaced."""
    left, leave = [], WorkerPool._leave

    def noted(pool: WorkerPool) -> None:
        left.extend(pool._threads)
        leave(pool)

    def ended() -> bool:
        for line in (places.E2B_SANDBOXES, places.E2B_BUILDS):
            with line._changed:
                line._changed.notify_all()  # Who waits there looks up, and hears that it is over.
        return not any(thread.is_alive() for thread in left)

    monkeypatch.setattr(WorkerPool, '_leave', noted)
    yield
    left += _begun
    _begun.clear()
    if left:
        with open_now.none_starts():
            assert _in_time(ended)


@pytest.fixture(autouse=True)
def a_command_that_ctrl_c_ends_does_not_end_pytest(monkeypatch: pytest.MonkeyPatch) -> None:
    """It leaves Python at once if a thread goes on. Here, one of an earlier test can."""
    monkeypatch.setattr('deepgym.cli_interrupt._threads_end', lambda: True)
