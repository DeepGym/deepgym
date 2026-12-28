"""run_cli ends every process the CLI leaves in its group, on any POSIX Python."""

import contextlib
import fcntl
import os
import pty
import signal
import subprocess
import sys
import termios
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

import deepgym
from deepgym.factory.builder_process import run_cli

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='process groups are POSIX')
_CLI = """import subprocess, sys
print('event', flush=True)
subprocess.Popen([sys.executable, '-c',
                  'import pathlib, sys, time; time.sleep(3); pathlib.Path(sys.argv[1]).touch()',
                  sys.argv[1]])
sys.exit(3)
"""
# A CLI that does not exit by itself. The process it starts writes a dot every 20 ms. Both
# end after 30 s, so a test that fails leaves nothing behind for long.
_CLI_THAT_STAYS = """import subprocess, sys, time
tick = 'open(sys.argv[1], "a").write("."); time.sleep(0.02)'
ticker = f'import sys, time\\nfor _ in range(1500): {tick}'
subprocess.Popen([sys.executable, '-c', ticker, sys.argv[1]])
time.sleep(30)
"""
_STOPS = ('SIGTERM', 'SIGHUP', 'SIGQUIT')
# A headless builder: it runs the CLI in argv[1] and exits as `deepgym build` does when it is
# interrupted. It starts as a shell starts a command, with the stop signals at their default,
# but for the one argv[3] names: that one it ignores, as a command under nohup ignores SIGHUP.
_BUILDER = f"""import os, signal, sys
from pathlib import Path
from deepgym.factory.builder_process import run_cli
for stop in {_STOPS}:
    signal.signal(getattr(signal, stop), signal.SIG_IGN if stop == sys.argv[3] else signal.SIG_DFL)
argv = [sys.executable, '-c', sys.argv[1], sys.argv[2]]
try:
    run_cli(argv, Path.cwd(), dict(os.environ), headless=True)
except KeyboardInterrupt:
    sys.exit(130)
"""
# Put before _BUILDER: the builder is sent SIGTERM the moment its CLI has started, before
# run_cli has run another line.
_STOP_AS_THE_CLI_STARTS = """import os, signal, subprocess
class Popen(subprocess.Popen):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        os.kill(os.getpid(), signal.SIGTERM)
subprocess.Popen = Popen
"""


def _builder_env() -> dict[str, str]:
    """The environment of a builder: it imports the deepgym this test does."""
    return {**os.environ, 'PYTHONPATH': str(Path(deepgym.__file__).parents[1])}


def _size(ticks: Path) -> int:
    """How much the ticker has written: nothing before it starts."""
    return ticks.stat().st_size if ticks.exists() else 0


@pytest.mark.parametrize('headless', [True, False])
def test_the_cli_group_is_killed_when_the_cli_exits(tmp_path: Path, headless: bool) -> None:
    marker = tmp_path / 'left-running-wrote'
    argv = [sys.executable, '-c', _CLI, str(marker)]
    started = time.monotonic()
    result = run_cli(argv, tmp_path, dict(os.environ), headless=headless)
    assert result.returncode == 3
    assert result.stdout == ('event\n' if headless else None)
    time.sleep(max(0.0, started + 5 - time.monotonic()))
    assert not marker.exists()  # Killed with the group before its write at 3 s.


@contextlib.contextmanager
def a_builder_with_its_cli_running(
    ticks: Path, ignored: str = ''
) -> Iterator[subprocess.Popen[bytes]]:
    """Start a headless builder that ignores the signal *ignored*; wait for its CLI's *ticks*."""
    with subprocess.Popen(
        [sys.executable, '-c', _BUILDER, _CLI_THAT_STAYS, str(ticks), ignored],
        cwd=ticks.parent,
        env=_builder_env(),
        stdout=subprocess.DEVNULL,
    ) as builder:
        started = time.monotonic()
        while not (ticks.exists() and ticks.stat().st_size):
            assert time.monotonic() < started + 20, 'the CLI never started'
            time.sleep(0.02)
        yield builder


@pytest.mark.parametrize('stop', _STOPS)
def test_a_headless_builder_told_to_stop_kills_the_cli_group_first(
    tmp_path: Path, stop: str
) -> None:
    ticks = tmp_path / 'ticks'

    with a_builder_with_its_cli_running(ticks) as builder:
        builder.send_signal(getattr(signal, stop))
        code = builder.wait(timeout=10)

    written = ticks.stat().st_size
    time.sleep(0.5)
    assert ticks.stat().st_size == written  # What the CLI left running is dead, not writing.
    assert code == 130  # The builder raised KeyboardInterrupt, as Ctrl-C does.


@pytest.mark.usefixtures('default_stops')
@pytest.mark.parametrize('stops', [['SIGTERM'], ['SIGHUP', 'SIGTERM']], ids=' and '.join)
def test_a_stop_that_another_thread_is_sent_ends_the_cli_too(
    tmp_path: Path, stops: list[str]
) -> None:
    """The system picks the thread, and may pick any in a builder that stood still. bash sends
    such a build two signals when its terminal is closed."""
    marker = tmp_path / 'the CLI ended by itself'
    cli = 'import os, pathlib, sys, time; print(os.getpid(), flush=True); time.sleep(20); '
    argv = [sys.executable, '-c', f'{cli}pathlib.Path(sys.argv[1]).touch()', str(marker)]
    groups = []

    def stop(line: str) -> None:  # on the thread that reads what the CLI prints
        groups.append(int(line))
        for name in stops:
            signal.pthread_kill(threading.get_ident(), getattr(signal, name))

    with pytest.raises(KeyboardInterrupt):
        run_cli(argv, tmp_path, dict(os.environ), headless=True, on_line=stop)

    assert not marker.exists()
    with pytest.raises(ProcessLookupError):
        os.killpg(groups[0], 0)


def test_a_stop_as_the_cli_starts_still_kills_its_group(tmp_path: Path) -> None:
    ticks = tmp_path / 'ticks'

    builder = subprocess.run(
        [sys.executable, '-c', _STOP_AS_THE_CLI_STARTS + _BUILDER, _CLI_THAT_STAYS, str(ticks), ''],
        cwd=tmp_path,
        env=_builder_env(),
        stdout=subprocess.DEVNULL,
        timeout=30,
    )
    written = _size(ticks)
    time.sleep(1)  # A CLI still alive starts its ticker, and it writes, in a fraction of this.

    assert _size(ticks) == written  # The group was killed before the builder exited.
    assert builder.returncode == 130  # Not killed by the SIGTERM, which leaves the group.


def test_a_builder_started_to_ignore_a_hangup_builds_on_after_one(tmp_path: Path) -> None:
    with a_builder_with_its_cli_running(tmp_path / 'ticks', ignored='SIGHUP') as builder:
        builder.send_signal(signal.SIGHUP)
        time.sleep(1)  # A builder that a hangup stops is gone in half of this.
        building = builder.poll() is None
        builder.send_signal(signal.SIGTERM)  # Ends the build, and its CLI with it.
        code = builder.wait(timeout=10)

    assert building
    assert code == 130


def test_a_closed_terminal_ends_an_interactive_build_in_order(tmp_path: Path) -> None:
    """Its hangup would end the builder at once, with its temporary folders left behind: a copy
    of the source's whole Git history is one."""
    ticks = tmp_path / 'ticks'
    terminal, held = pty.openpty()
    interactive = _BUILDER.replace('headless=True', 'headless=False')
    builder = subprocess.Popen(
        [sys.executable, '-c', interactive, _CLI_THAT_STAYS, str(ticks), ''],
        cwd=tmp_path,
        env=_builder_env(),
        stdin=held,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        preexec_fn=lambda: fcntl.ioctl(0, termios.TIOCSCTTY, 0),  # Its terminal, as a shell's.
    )
    os.close(held)
    try:
        started = time.monotonic()
        while not _size(ticks):
            assert time.monotonic() < started + 20, 'the CLI never started'
            time.sleep(0.02)
        os.close(terminal)
        code = builder.wait(timeout=10)
    finally:
        builder.kill()
        builder.wait()

    written = _size(ticks)
    time.sleep(0.5)
    assert _size(ticks) == written  # The CLI's group is dead.
    assert code == 130  # KeyboardInterrupt, which each finally of the build sees.


@pytest.fixture
def default_stops() -> Iterator[list[signal.Signals]]:
    """Put the stop signals at their default for one test, whatever pytest was started with."""
    stops = [getattr(signal, stop) for stop in _STOPS]
    before = {stop: signal.signal(stop, signal.SIG_DFL) for stop in stops}
    before[signal.SIGINT] = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield stops
    for stop, handler in before.items():
        signal.signal(stop, handler)


@pytest.mark.usefixtures('default_stops')
@pytest.mark.parametrize('headless', [True, False])
def test_only_a_headless_builder_takes_sigterm_while_its_cli_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, headless: bool
) -> None:
    seen = []
    wait = subprocess.Popen.wait

    def look_and_wait(process: subprocess.Popen[str]) -> int:
        seen.append(signal.getsignal(signal.SIGTERM) != signal.SIG_DFL)
        return wait(process)

    monkeypatch.setattr(subprocess.Popen, 'wait', look_and_wait)

    run_cli([sys.executable, '-c', 'pass'], tmp_path, dict(os.environ), headless=headless)

    assert set(seen) == {headless}  # Each time the builder waited.


@pytest.mark.usefixtures('default_stops')
def test_a_builder_off_the_main_thread_still_runs_its_cli(tmp_path: Path) -> None:
    argv = [sys.executable, '-c', 'print("event")']
    results = []
    builder = threading.Thread(
        target=lambda: results.append(run_cli(argv, tmp_path, dict(os.environ), headless=True))
    )

    builder.start()
    builder.join(30)

    assert [result.stdout for result in results] == ['event\n']


@pytest.mark.parametrize('headless', [True, False])
def test_stop_signals_are_at_their_default_again_once_the_cli_has_exited(
    tmp_path: Path, default_stops: list[signal.Signals], headless: bool
) -> None:
    run_cli([sys.executable, '-c', 'pass'], tmp_path, dict(os.environ), headless=headless)

    assert [signal.getsignal(stop) for stop in default_stops] == [signal.SIG_DFL] * 3
