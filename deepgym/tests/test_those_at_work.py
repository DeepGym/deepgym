"""Whom the end of one process of an answer spares: those that the verifier has at work.

The launcher here notes each sweep and does nothing. In case a mistake ever leaves it out, the
programs that a sweep runs are stand-ins too, in each process. So no test ends anything but what it
started. With the real sweep they are in ``test_ends_its_own.py``."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from deepgym import solution_runtime as runtime

pytestmark = pytest.mark.skipif(sys.platform != 'linux', reason='only in a Linux sandbox')

_LAUNCHER = """
import json, os, sys, time
log, *command = sys.argv[1:]
if any('kill' in part for part in command):
    with open(log, 'a') as file:
        print(json.dumps([command[0], *sorted(command[6:])]), file=file)
    sys.exit()
if command[-1] == 'pass':  # as the first look at the launcher does: until something was swept
    open(f'{log}-looks', 'x').close()
    while not os.path.getsize(log):
        time.sleep(0.01)
os.execvp(command[0], command)
"""
_ALL = ['bash']
_PYTHON = 'python-of-solutions'


def _sparing(*procs: subprocess.Popen) -> list[str]:
    return [_PYTHON, *sorted(str(proc.pid) for proc in procs)]


Start = Callable[[], subprocess.Popen]
Sweeps = Callable[[], list[list[str]]]


@pytest.fixture
def sweeps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Sweeps:
    """Tells of each sweep so far: its program, and the processes that it spares."""
    (log := tmp_path / 'sweeps').touch()
    launcher = [sys.executable, '-I', '-S', '-c', _LAUNCHER, str(log)]
    monkeypatch.setenv('DEEPGYM_ISOLATION', json.dumps({'kind': 'user', 'prefix': launcher}))
    monkeypatch.setenv('DEEPGYM_NOTES', str(tmp_path))
    monkeypatch.setenv('DEEPGYM_BEGAN', '100.0')
    monkeypatch.setenv('DEEPGYM_PYTHON', _PYTHON)
    (stand_ins := tmp_path / 'bin').mkdir()
    for program in ('bash', 'bwrap', _PYTHON):
        (stand_ins / program).write_text('#!/bin/sh\n')
        (stand_ins / program).chmod(0o755)
    monkeypatch.setenv('PATH', f'{stand_ins}:{os.environ["PATH"]}')
    return lambda: [json.loads(line) for line in log.read_text().splitlines()]


@pytest.fixture
def start(sweeps: Sweeps) -> Iterator[Start]:
    """Starts a process as a solution's is."""
    started = []

    def start() -> subprocess.Popen:
        started.append(runtime._popen(['sleep', '60'], start_new_session=True))
        return started[-1]

    yield start
    for proc in started:
        proc.kill()
        proc.wait()


def test_an_end_spares_those_at_work(start: Start, sweeps: Sweeps, tmp_path: Path) -> None:
    one, two, three = start(), start(), start()
    assert len([*tmp_path.glob('.at-work*')]) == 3
    for proc in (one, two, three):
        runtime._kill(proc)
    assert sweeps() == [_sparing(two, three), _sparing(three), _ALL]
    assert not [*tmp_path.glob('.at-work*')]  # Each end looks at all that there are.


def test_what_ends_them_gets_no_other_variable_than_path(
    start: Start, monkeypatch: pytest.MonkeyPatch
) -> None:
    one, two = start(), start()
    given = []
    monkeypatch.setattr(
        subprocess, 'Popen', lambda command, *, env, **_: contextlib.nullcontext(given.append(env))
    )
    for proc in (one, two):  # the first spares the other, the second is that of all
        runtime._kill(proc)
    assert given == [{'PATH': os.environ['PATH']}] * 2


@pytest.mark.skipif(os.geteuid() == 0, reason='root may write everywhere')
@pytest.mark.parametrize('folder', ['gone', 'read-only', 'unreadable'])
def test_without_a_folder_for_notes_it_is_that_of_all(
    start: Start, sweeps: Sweeps, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: str
) -> None:
    (tmp_path / 'read-only').mkdir(mode=0o500)
    (unreadable := tmp_path / 'unreadable').mkdir(mode=0o300)
    monkeypatch.setenv('DEEPGYM_NOTES', str(tmp_path / folder))
    one, _ = start(), start()
    runtime._kill(one)
    runtime._note_report()  # as every first start does
    said = runtime._reported_elsewhere()
    unreadable.chmod(0o700)  # or pytest could not delete it
    assert (sweeps(), said) == ([_ALL], None)


def test_so_it_is_where_a_folder_cannot_be_locked(
    start: Start, sweeps: Sweeps, monkeypatch: pytest.MonkeyPatch
) -> None:
    one, _ = start(), start()
    monkeypatch.setattr(fcntl, 'LOCK_EX', 0)  # which the system refuses
    runtime._kill(one)
    assert sweeps() == [_ALL]


def test_the_end_of_another_process_of_the_verifier_does_too(start: Start, sweeps: Sweeps) -> None:
    mine = start()
    worker = """
from deepgym import solution_runtime as runtime
runtime._start_watcher()
runtime._watch_group(runtime._popen(['sleep', '60'], start_new_session=True).pid)
"""
    subprocess.run([sys.executable, '-c', worker], check=True, timeout=30)
    assert sweeps() == [_sparing(mine)]


@pytest.mark.parametrize(
    ('ends', 'waits'),
    [('os.kill(os.getpid(), 9)', True), ('os.kill(os.getpid(), 9)', False), ('os._exit(0)', True)],
    ids=['killed', 'killed, and nobody has waited for it', 'by itself'],
)
def test_what_a_process_of_the_verifier_has_started_is_left_behind_when_that_ends(
    start: Start, sweeps: Sweeps, ends: str, waits: bool
) -> None:
    one, other = start(), start()
    starts = f"""
import os, subprocess
from deepgym import solution_runtime as runtime
started = runtime._popen(['sleep', '60'], stdout=subprocess.DEVNULL, start_new_session=True)
print(started.pid, flush=True)
{ends}
"""
    with subprocess.Popen([sys.executable, '-c', starts], stdout=subprocess.PIPE) as worker:
        left = int(worker.stdout.read())
        os.waitid(os.P_PID, worker.pid, os.WEXITED | os.WNOWAIT)
        if waits:
            worker.wait()
        runtime._kill(one)
    os.kill(left, signal.SIGKILL)
    assert sweeps() == [_sparing(other)]


def test_an_end_waits_for_a_start(
    start: Start, sweeps: Sweeps, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One that has just been started is not noted yet."""
    begun, may_go_on, procs = threading.Event(), threading.Event(), []

    def since(pid: int, real: Callable = runtime._since) -> str:
        begun.set()
        assert may_go_on.wait(30)
        return real(pid)

    monkeypatch.setattr(runtime, '_since', since)
    starts = threading.Thread(target=lambda: procs.append(start()))
    ends = threading.Thread(target=runtime._sweep_solver_user)
    starts.start()
    assert begun.wait(30)
    ends.start()
    ends.join(0.5)
    assert sweeps() == []
    may_go_on.set()
    for thread in (starts, ends):
        thread.join(30)
    assert sweeps() == [_sparing(*procs)]


@pytest.mark.usefixtures('no_garbage_collection')
def test_an_alarm_of_the_verifier_stays_its_own_while_an_end_waits(
    start: Start, tmp_path: Path
) -> None:
    def ring(*_: object) -> None:
        raise TimeoutError('my own')

    one, before = start(), signal.signal(signal.SIGALRM, ring)
    held = os.open(tmp_path / '.in-line', os.O_RDWR)
    fcntl.flock(held, fcntl.LOCK_EX)  # as another process of the verifier does
    try:
        with pytest.raises(TimeoutError, match='my own'):
            signal.setitimer(signal.ITIMER_REAL, 0.2)
            runtime._kill(one)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)
        os.close(held)


def test_a_signal_handler_may_start_one_meanwhile_and_fork(sweeps: Sweeps) -> None:
    """It would wait for its own thread otherwise, and so would what it waits for."""
    handler = """
import os
from deepgym import solution_runtime as runtime
with runtime._one_by_one() as notes:
    with runtime._one_by_one() as same:
        assert notes and same == notes
    if not (child := os.fork()):
        with runtime._one_by_one() as same:
            os._exit(same != notes)
    assert os.waitpid(child, 0)[1] == 0
"""
    subprocess.run([sys.executable, '-c', handler], check=True, timeout=30)


def test_another_process_waits(sweeps: Sweeps) -> None:
    waits = """
import os, time
from deepgym import solution_runtime as runtime
heard, says = os.pipe()
if not (child := os.fork()):
    with runtime._one_by_one():
        os.write(says, b'1')
        time.sleep(0.5)
        os.write(says, b'2')
    os._exit(0)
assert os.read(heard, 1) == b'1'
with runtime._one_by_one():
    os.set_blocking(heard, False)
    assert os.read(heard, 1) == b'2'
os.waitpid(child, 0)
"""
    subprocess.run([sys.executable, '-c', waits], check=True, timeout=30)


def test_a_process_forked_meanwhile_holds_nobody_back(sweeps: Sweeps) -> None:
    forks = """
import os, time
from deepgym import solution_runtime as runtime
with runtime._one_by_one():
    if not (child := os.fork()):
        time.sleep(60)
        os._exit(0)
with runtime._one_by_one():
    os.kill(child, 9)
"""
    subprocess.run([sys.executable, '-c', forks], check=True, timeout=30)


def test_it_spares_the_first_look_at_the_launcher(
    sweeps: Sweeps, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runtime, '_preflight_passed', False)
    looks = threading.Thread(target=runtime._preflight)
    looks.start()
    while not (tmp_path / 'sweeps-looks').exists():
        time.sleep(0.01)
    runtime._sweep_solver_user()
    looks.join(30)
    [[_, *spared]] = sweeps()
    assert len(spared) == 1


@pytest.mark.parametrize('began', ['other', 'starter'])
def test_one_that_is_gone_is_not_at_work(
    start: Start, sweeps: Sweeps, tmp_path: Path, began: str
) -> None:
    """Not even if another process has its number now, or that of who started it."""
    gone, other = start(), start()
    gone.kill()
    gone.wait()
    note = next(tmp_path.glob(f'.at-work-100.0-{other.pid}-*'))
    fields = note.name.split('-')
    fields[{'other': -3, 'starter': -1}[began]] += '0'  # as if that one had begun at another time
    note.rename(tmp_path / '-'.join(fields))
    runtime._sweep_solver_user()
    assert sweeps() == [_ALL]


def test_one_whose_first_thread_has_ended_is_at_work(sweeps: Sweeps) -> None:
    """A compiled answer may go on in the others. In /proc it is a zombie then."""
    goes_on = """
import ctypes, platform, threading, time
threading.Thread(target=time.sleep, args=(60,)).start()
ctypes.CDLL(None).syscall({'x86_64': 60, 'aarch64': 93}[platform.machine()], 0)
"""
    proc = runtime._popen([sys.executable, '-c', goes_on], start_new_session=True)
    while runtime._stat(str(proc.pid))[0] != 'Z':
        time.sleep(0.01)
    runtime._sweep_solver_user()
    assert (proc.poll(), sweeps()) == (None, [_sparing(proc)])
    proc.kill()
    proc.wait()


def test_one_that_proc_hides_is_at_work(
    start: Start, sweeps: Sweeps, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As it may do with those of another user (hidepid)."""
    one, two, three = start(), start(), start()
    monkeypatch.setattr(runtime, '_stat', os.readlink)  # which finds nothing by that name
    for proc in (one, two):
        runtime._kill(proc)
    assert sweeps() == [_sparing(two, three), _sparing(three)]
