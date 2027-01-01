"""What SIGTERM and SIGHUP do in the process of a command, beside Ctrl-C's SIGINT."""

from __future__ import annotations

import signal
import threading
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path

import pytest

from deepgym import cli_interrupt
from deepgym.worker_pool import ctrl_c_does, nothing
from tests.test_ctrl_c import _LONG_S, _running

STOPS = (signal.SIGTERM, signal.SIGHUP)


def _is_ctrl_c(stop: signal.Signals) -> bool:
    """Whether *stop* interrupts what runs. One that got out of a test would end all of pytest."""
    try:
        signal.raise_signal(stop)
    except KeyboardInterrupt:
        return True
    return False


@pytest.fixture
def default(heeds_ctrl_c: None, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Both do in this process what they do in one that a shell has started."""
    monkeypatch.setattr(cli_interrupt, '_stopped', None)  # Another test may have ended a command.
    before = {stop: signal.signal(stop, signal.SIG_DFL) for stop in STOPS}
    yield
    for stop, handler in before.items():
        signal.signal(stop, handler)


@pytest.mark.usefixtures('default')
@pytest.mark.parametrize('fails', [False, True])
def test_afterwards_they_do_what_they_did(fails: bool) -> None:
    with suppress(ValueError), cli_interrupt.stops_are_ctrl_c():
        assert signal.SIG_DFL not in map(signal.getsignal, STOPS)
        if fails:
            raise ValueError

    assert [*map(signal.getsignal, STOPS)] == [signal.SIG_DFL] * 2


@pytest.mark.usefixtures('default')
@pytest.mark.parametrize('ctrl_c', [signal.default_int_handler, signal.SIG_IGN], ids=['on', 'off'])
def test_neither_cuts_off_what_ctrl_c_may_not(ctrl_c: object) -> None:
    """Ctrl-C is off in what a script starts in the background."""
    signal.signal(signal.SIGINT, ctrl_c)
    for stop in STOPS:
        with cli_interrupt.stops_are_ctrl_c():
            with ctrl_c_does(nothing):
                assert not _is_ctrl_c(stop)
            assert _is_ctrl_c(stop)


@pytest.mark.usefixtures('default')
def test_two_that_come_together_are_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """``timeout`` ends all that it has started, and a program between passes that on."""
    monkeypatch.setattr(cli_interrupt, '_ONE_PRESS_S', _LONG_S)
    with cli_interrupt.stops_are_ctrl_c():
        assert _is_ctrl_c(signal.SIGTERM)
        assert not _is_ctrl_c(signal.SIGTERM)
        monkeypatch.setattr(cli_interrupt, '_ONE_PRESS_S', 0)
        assert _is_ctrl_c(signal.SIGTERM)


def test_a_command_in_another_thread_runs_all_the_same() -> None:
    """Only Python's main thread may set what a signal does."""
    ran = []
    command = cli_interrupt.stops_are_ctrl_c()(ran.append)

    thread = threading.Thread(target=command, args=[1])
    thread.start()
    thread.join()

    assert ran == [1]


@pytest.mark.usefixtures('default')
def test_ctrl_c_stays_off_where_it_is_off() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    with ctrl_c_does(signal.SIG_DFL):
        assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN


@pytest.mark.parametrize('stop', ['SIGTERM', 'SIGINT'])
@pytest.mark.parametrize('first', [False, True], ids=['', 'as the first process of a container'])
def test_while_the_sandboxes_are_counted_no_other_ends_it(
    first: bool, stop: str, tmp_path: Path
) -> None:
    """Nobody has read yet that there are any. The first process of a container can't end itself by
    a signal."""
    program = f"""
import os, signal, time
from deepgym import cli_interrupt

if {first}:
    os.kill = print

def slowly():
    time.sleep(0.1)
    signal.raise_signal(signal.{stop})

cli_interrupt.kill_running = slowly
with cli_interrupt.stops_are_ctrl_c():
    try:
        signal.raise_signal(signal.SIGTERM)
    except KeyboardInterrupt:
        cli_interrupt.end()
"""
    with _running(tmp_path, program) as process:
        said = process.communicate(timeout=_LONG_S)[1]

    assert (process.returncode, said) == (143 if first else -15, '\nInterrupted.\n')


def test_a_daemon_holds_the_end_up_no_longer_than_python_does(tmp_path: Path) -> None:
    program = """
import threading, time
from deepgym import cli_interrupt

threading.Thread(target=time.sleep, args=[600], daemon=True).start()
print(cli_interrupt._threads_end())
"""
    with _running(tmp_path, program) as process:
        assert process.communicate(timeout=_LONG_S)[0] == 'True\n'
