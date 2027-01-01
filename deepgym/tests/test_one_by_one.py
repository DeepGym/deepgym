"""The lock for whoever starts or ends a process of an answer in a sandbox (``_one_by_one``), at the
moments that are hard to meet: a signal handler goes off, or a process of the verifier is killed.

The launcher here only takes its time, so no test ends anything but what it started."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from deepgym import solution_runtime as runtime

pytestmark = pytest.mark.skipif(sys.platform != 'linux', reason='only in a Linux sandbox')

_LAUNCHER = """
import pathlib, sys, time
folder = pathlib.Path(sys.argv[1])
(folder / 'begun').touch()
time.sleep(1)
(folder / 'ended').touch()
"""


@pytest.fixture(autouse=True)
def sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    launcher = [sys.executable, '-I', '-S', '-c', _LAUNCHER, str(tmp_path)]
    monkeypatch.setenv('DEEPGYM_ISOLATION', json.dumps({'kind': 'user', 'prefix': launcher}))
    monkeypatch.setenv('DEEPGYM_NOTES', str(tmp_path))
    monkeypatch.setenv('DEEPGYM_BEGAN', '100.0')


_HANDLER = """
import contextlib, fcntl, os, select, time
from deepgym import solution_runtime as runtime

def goes_in():
    with runtime._one_by_one() as notes:
        return notes is not None

def is_held():
    with open(os.path.join(os.environ['DEEPGYM_NOTES'], '.in-line')) as other:
        try:
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False

def forks(goes_on=lambda: None):
    if not (child := os.fork()):
        right = goes_in()
        goes_on()
        os._exit(not (right and goes_in()))
    return child

def right(child):
    return os.waitpid(child, 0)[1] == 0

def as_a_signal_comes(at, handler, real=fcntl.flock):
    def flock(file, how):
        if at == 'before':
            fcntl.flock = real
            handler()
        real(file, how)
        if at == 'after' and fcntl.flock is not real:
            fcntl.flock = real
            handler()
    fcntl.flock = flock

"""


def _run(script: str) -> None:
    command = [sys.executable, '-W', 'ignore', '-c', _HANDLER + script]
    subprocess.run(command, check=True, timeout=30)


@pytest.mark.parametrize('at', ['before', 'after'])
def test_a_handler_gets_in_just_as_its_thread_gets_the_lock(at: str) -> None:
    """And so does a process that it forks. They would wait for their own thread otherwise."""
    _run(f"""
said = []
as_a_signal_comes({at!r}, lambda: said.extend([goes_in(), right(forks())]))
assert goes_in() and said == [True, True]
""")


def test_its_thread_keeps_the_lock_while_a_process_that_a_handler_forked_comes_and_goes() -> None:
    _run("""
with runtime._one_by_one():
    assert right(forks())
    assert is_held()
""")


@pytest.mark.parametrize('cuts_off', [False, True], ids=['goes on', 'is cut off'])
def test_a_process_that_a_handler_forked_may_live_on(cuts_off: bool) -> None:
    """It holds nobody back, whatever its parent does, and is one like any other from then on."""
    _run(f"""
goes_on, begins = os.pipe()
heard, says = os.pipe()

def lives_on():
    os.write(says, b'1')
    for _ in range(2):
        os.read(goes_on, 1)
        with runtime._one_by_one():
            assert is_held()
            os.write(says, b'1')

def handler():
    children.append(forks(lives_on))
    os.read(heard, 1)
    if {cuts_off}:
        raise TimeoutError

children = []
as_a_signal_comes('after', handler)
with contextlib.suppress(TimeoutError):
    goes_in()
assert not is_held()
os.write(begins, b'1')
os.read(heard, 1)
with runtime._one_by_one():
    os.write(begins, b'1')
    assert not select.select([heard], [], [], 0.5)[0]  # The second time it has to wait.
assert right(*children)
""")


def test_one_that_is_forked_just_as_the_file_is_open_holds_nobody_back() -> None:
    """A signal that comes during ``open()`` is handled before anything can name the file."""
    _run("""
goes_on, begins = os.pipe()

def goes_in_when_told():  # At its own pace, is_held() could find it inside.
    os.close(begins)  # So it ends with its parent.
    os._exit(not (os.read(goes_on, 1) and goes_in()))

def opens(*args, real=open, **options):
    file, runtime.open = real(*args, **options), real
    children.append(os.fork() or goes_in_when_told())
    return file

children, runtime.open = [], opens
assert goes_in() and not is_held()
os.write(begins, b'1')
assert right(*children)
""")


def test_one_that_is_forked_at_any_other_time_waits_from_the_start() -> None:
    _run("""
goes_on, begins = os.pipe()
heard, says = os.pipe()
if not (child := os.fork()):
    os.read(goes_on, 1)
    goes_in()
    os.write(says, b'1')
    os._exit(0)
with runtime._one_by_one():
    os.write(begins, b'1')
    assert not select.select([heard], [], [], 0.5)[0]
assert right(child)
""")


def test_one_that_is_forked_while_its_thread_waits_for_another_process_waits_too() -> None:
    """That one may be at a sweep, which would end what this one starts."""
    _run("""
heard, says = os.pipe()
if not (other := os.fork()):
    with runtime._one_by_one():
        os.write(says, b'has it')
        time.sleep(1)
        os.write(says, b'has left')
    os._exit(0)

def is_right():
    os._exit(not (goes_in() and select.select([heard], [], [], 0)[0]))

children = []
assert os.read(heard, 6) == b'has it'  # On a busy machine it may have left by now.
as_a_signal_comes('before', lambda: children.append(os.fork() or is_right()))
assert goes_in() and right(*children) and right(other)
""")


def test_an_alarm_that_cuts_off_the_end_leaves_nobody_waiting() -> None:
    _run("""
def cut_off(*_):
    raise TimeoutError

end, contextlib.ExitStack.__exit__ = contextlib.ExitStack.__exit__, cut_off
with contextlib.suppress(TimeoutError):
    goes_in()
contextlib.ExitStack.__exit__ = end
assert not is_held()
""")


_CUT_OFF = {
    'by its end': '',
    "by the verifier's alarm as it starts": """
def cut_off(*args, real=subprocess.Popen._execute_child):
    real(*args)
    raise TimeoutError

subprocess.Popen._execute_child = cut_off
""",
    'by that alarm as it runs': """
def cut_off(*_):
    raise TimeoutError

def starts(*args, real=subprocess.Popen._execute_child):
    real(*args)
    signal.setitimer(signal.ITIMER_REAL, 0.5)

signal.signal(signal.SIGALRM, cut_off)
subprocess.Popen._execute_child = starts
""",
}


@pytest.mark.parametrize('how', _CUT_OFF.values(), ids=_CUT_OFF)
def test_who_comes_next_waits_for_a_sweep_that_nobody_waits_for(tmp_path: Path, how: str) -> None:
    """It would end what is started meanwhile."""
    sweeps = f"""
import contextlib, signal, subprocess, time
from deepgym import solution_runtime as runtime
{how}
with contextlib.suppress(TimeoutError):
    runtime._sweep_solver_user()
time.sleep(60)
"""
    with subprocess.Popen([sys.executable, '-c', sweeps]) as verifier:
        while verifier.poll() is None and not (tmp_path / 'begun').exists():
            time.sleep(0.01)
        assert (tmp_path / 'begun').exists()
        if not how:
            verifier.kill()
        with runtime._one_by_one():
            assert (tmp_path / 'ended').exists()
        verifier.kill()
    # The sweep runs as the user of the solutions, none of which may lock that file.
    assert (tmp_path / '.in-line').stat().st_mode & 0o777 == 0o600
