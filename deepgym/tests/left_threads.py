"""Ctrl-C in a test: the threads that it leaves must not reach into the next one, or end pytest."""

import signal
from collections.abc import Iterator

import pytest

from deepgym.sandboxes import open_now
from deepgym.worker_pool import WorkerPool

_WAIT = 60


@pytest.fixture
def heeds_ctrl_c(no_garbage_collection: None) -> Iterator[None]:
    """A program that was started in the background ignores it, and pytest can be one."""
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, before)


@pytest.fixture(autouse=True)
def none_is_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """Another test may have left stand-ins for sandboxes that were never open."""
    monkeypatch.setattr(open_now, '_open', type(open_now._open)())


@pytest.fixture(autouse=True)
def what_a_pool_left_ends_with_its_test(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """It would go on in the next test, and call what that one has replaced."""
    left, leave = [], WorkerPool._leave

    def noted(pool: WorkerPool) -> None:
        left.extend(pool._threads)
        leave(pool)

    monkeypatch.setattr(WorkerPool, '_leave', noted)
    yield
    for thread in left:
        thread.join(_WAIT)
        assert not thread.is_alive()


@pytest.fixture(autouse=True)
def a_command_that_ctrl_c_ends_does_not_end_pytest(monkeypatch: pytest.MonkeyPatch) -> None:
    """It leaves Python at once if a thread goes on. Here, one of an earlier test can."""
    monkeypatch.setattr('deepgym.cli_interrupt._threads_end', lambda: True)
