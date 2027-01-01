"""The watcher of a process tells whoever grades in it whether a stop of everything came."""

from __future__ import annotations

import contextlib
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from deepgym import process_groups
from deepgym.process_groups import was_stopped
from tests import test_builder_process
from tests.test_ctrl_c import _LONG_S, _until

default_stops = test_builder_process.default_stops  # Bound here so pytest finds it by name.
pytestmark = pytest.mark.usefixtures('own_watcher')
_LINUX = pytest.mark.skipif(sys.platform != 'linux', reason='only Linux says what is on its way')


@pytest.fixture
def own_watcher(
    default_stops: list[signal.Signals], monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Let the test start its own watcher and judges, with each stop at its default. In the
    background pytest may ignore SIGINT and SIGHUP, and then so does all that it starts, like the
    watcher of an earlier test."""
    monkeypatch.setattr(process_groups, '_watcher', None)
    yield
    if process_groups._watcher:
        with process_groups._watcher as watcher:
            watcher.kill()


def _hold(watcher: subprocess.Popen) -> None:
    """Stop *watcher*, so that a signal which would end it stays on its way until it goes on."""
    watcher.send_signal(signal.SIGSTOP)
    os.waitid(os.P_PID, watcher.pid, os.WSTOPPED)


def test_all_who_ask_at_once_hear_of_it() -> None:
    """Popen lets one of them look, and tells the others that the watcher still runs."""
    for _ in range(5):
        witness, together = process_groups.watcher(), threading.Barrier(8)
        witness.terminate()
        time.sleep(0.2)

        def ask(_: int) -> bool:
            together.wait(_LONG_S)
            return was_stopped(witness, wait=False)

        with ThreadPoolExecutor(8) as pool:
            assert all(pool.map(ask, range(8)))


@_LINUX
def test_nobody_is_told_that_it_did_not_come_while_the_watcher_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The end of a Python takes longer than that of Docker's CLI, or of a verifier that gives a 0
    if it is interrupted."""
    monkeypatch.setattr(process_groups, 'STOP_SHOWS_S', _LONG_S)
    _hold(witness := process_groups.watcher())
    witness.terminate()
    with ThreadPoolExecutor(1) as pool:
        told = pool.submit(was_stopped, witness, wait=False)
        time.sleep(0.2)
        witness.send_signal(signal.SIGCONT)

        assert told.result(_LONG_S)


@_LINUX
def test_ctrl_c_ends_the_watcher_as_other_signals_do() -> None:
    """Python would make an exception of it, and nothing would show that it is about to end."""
    about = Path(f'/proc/{process_groups.watcher().pid}')

    def waits() -> bool:
        with contextlib.suppress(FileNotFoundError):  # It opens and closes files as it starts.
            return any('eventpoll' in os.readlink(file) for file in (about / 'fd').iterdir())
        return False

    _until(waits)
    caught = re.search(r'SigCgt:\s*(\w+)', (about / 'status').read_text())[1]

    assert not int(caught, 16) & 1 << signal.SIGINT - 1


def test_one_that_runs_on_shows_no_stop() -> None:
    assert not was_stopped(process_groups.watcher(), wait=False)


@pytest.mark.parametrize(
    ('name', 'value'),
    [('platform', 'win32'), ('frozen', True), ('executable', ''), ('executable', None)],
)
def test_none_is_started_where_none_can_run(
    name: str, value: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A frozen program is its own Python, and would do all its work once more."""

    def start(*_: object, **__: object) -> None:
        raise AssertionError('it was started')

    monkeypatch.setattr(process_groups, '_watcher', None)
    monkeypatch.setattr(subprocess, 'Popen', start)
    monkeypatch.setattr(sys, name, value, raising=False)

    assert process_groups.watcher_if_any() is None
