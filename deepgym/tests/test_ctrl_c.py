"""One Ctrl-C ends a command, and what it had started: nobody waits for what is queued or runs."""

from __future__ import annotations

import fcntl
import json
import os
import pty
import re
import select
import signal
import subprocess
import sys
import termios
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from deepgym.factory.scaffold import scaffold
from tests.test_answer_inputs import gym as halves  # noqa: F401
from tests.test_answer_inputs import patch

_SRC = Path(__file__).parents[1] / 'src'
_DEEPGYM = 'from deepgym.cli import main; main()'
_LONG_S = 60
"""Far more than any of this takes. What is waited for without end takes ten minutes."""
_HANGS = """import os, time
from pathlib import Path
Path({started!r}, str(os.getpid())).touch()
time.sleep(600)
"""
_MODEL_HANGS = """from deepgym import screen_ready, screen_runner
screen_ready.lacking = lambda *args, **options: (None, None)
screen_runner.make_runner = lambda *args, **options: lambda *task: exec({hangs!r})
"""


@contextmanager
def _running(
    tmp_path: Path, code: str, *args: str, terminal: int | None = None
) -> Iterator[subprocess.Popen[str]]:
    """Python with *code*, in a process group of its own, as a shell gives each command one. Its
    output is in pipes, or on *terminal*, which is then its own as well."""
    env = {'HOME': str(tmp_path), 'PATH': os.environ['PATH'], 'PYTHONPATH': str(_SRC)}
    env |= {name: os.environ[name] for name in ('LD_LIBRARY_PATH',) if name in os.environ}
    streams = {'stdout': subprocess.PIPE, 'stderr': subprocess.PIPE}
    if terminal is not None:
        streams = dict.fromkeys(('stdin', 'stdout', 'stderr'), terminal)
        env['TERM'] = 'xterm'

    def start() -> None:
        for stop in (signal.SIGINT, signal.SIGHUP):  # pytest may ignore them in the background.
            signal.signal(stop, signal.SIG_DFL)
        if terminal is not None:
            fcntl.ioctl(0, termios.TIOCSCTTY, 0)

    with subprocess.Popen(
        [sys.executable, '-c', code, *args],
        cwd=tmp_path,
        env=env,
        text=True,
        start_new_session=True,
        preexec_fn=start,
        **streams,
    ) as process:
        try:
            yield process
        finally:
            process.kill()


def _until(holds: Callable[[], object]) -> None:
    end = time.monotonic() + _LONG_S
    while not holds():
        assert time.monotonic() < end
        time.sleep(0.02)


def _runs(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _after_ctrl_c(
    process: subprocess.Popen[str], read: bool = True, stop: signal.Signals = signal.SIGINT
) -> str:
    """Press Ctrl-C, or send another *stop*, wait until *process* is over, and return what it said
    on stderr. If that is not *read*, nobody has its output open any more."""
    if not read:
        process.stdout.close()
        process.stderr.close()
    os.killpg(process.pid, stop)
    process.wait(_LONG_S)
    return process.stderr.read() if read else ''


@pytest.mark.parametrize('read', [True, False], ids=['read', 'read by nobody'])
@pytest.mark.parametrize('command', ['run-batch', 'check', 'qa', 'screen'])
def test_one_ctrl_c_ends_a_command_with_what_it_runs(
    command: str, read: bool, tmp_path: Path
) -> None:
    """The verifier hangs, or for ``screen`` the model. With a plain pool each run that is queued
    would hang too. The same Ctrl-C ends a ``| tee``, and nobody reads what the command says then:
    for ``screen`` that is also its total, on the way out."""
    (started := tmp_path / 'started').mkdir()
    gym = scaffold('gym', 'function', tmp_path)
    code, hangs = _DEEPGYM, _HANGS.format(started=str(started))
    args, at_once = [str(gym)], 1
    if command == 'screen':
        code = _MODEL_HANGS.format(hangs=hangs) + code
        args += ['--model', 'x', '--out', 'screen.jsonl', '--allow-local-exec']
    else:
        (gym / 'verifier.py').write_text(hangs)
        metadata = json.loads((gym / 'metadata.json').read_text())
        (gym / 'metadata.json').write_text(json.dumps(metadata | {'timeout': 600}))
    if command == 'run-batch':
        for number in range(5):
            (tmp_path / f'answers/{number}.py').parent.mkdir(exist_ok=True)
            (tmp_path / f'answers/{number}.py').touch()
        args = ['--task', 't', '--verifier', str(gym / 'verifier.py'), '--timeout', '600']
        args += ['--solutions-dir', str(tmp_path / 'answers'), '--max-parallel', '2']
        at_once = 2

    with _running(tmp_path, code, command, *args, '--mode', 'local') as process:
        _until(lambda: len([*started.iterdir()]) >= at_once)
        said = _after_ctrl_c(process, read)

    judges = [int(path.name) for path in started.iterdir()]
    assert process.returncode == 130 and 'Traceback' not in said
    assert not (tmp_path / 'screen.jsonl').exists()  # It would hold no attempt.
    assert not read or '\nInterrupted.\n' in said
    _until(lambda: not any(map(_runs, judges)))
    if command == 'run-batch':
        assert len(judges) == 2  # None of the three that were queued.


def test_on_a_terminal_too_that_is_the_last_line(halves: Path, tmp_path: Path) -> None:  # noqa: F811
    """There ``qa`` names the inputs that run, in a line that it renews. This one never ends."""
    (tmp_path / 'mine').mkdir()
    (tmp_path / 'mine/two.diff').write_text(patch('2'))
    (tmp_path / 'mine/two.py').write_text('import time\ntime.sleep(600)\n')
    args = ['--answers', 'mine', '--reruns', '0', '--mode', 'local']
    ours, its = pty.openpty()
    shown = b''

    def shows(text: bytes) -> bool:
        nonlocal shown
        while select.select([ours], [], [], 0)[0] and (more := os.read(ours, 4096)):
            shown += more
        return text in shown

    with _running(tmp_path, _DEEPGYM, 'qa', str(halves), *args, terminal=its) as process:
        _until(lambda: shows(b'Running mine/two.py (0:00:01)'))
        os.write(ours, b'\x03')
        _until(lambda: shows(b'Interrupted.') and process.poll() is not None)
    shows(b'')
    os.close(its)
    os.close(ours)

    assert process.returncode == 130
    assert re.search(rb'Running mine/two\.py \(0:0\d:\d\d\)\^C\r\nInterrupted\.\r\n\Z', shown)


@pytest.mark.parametrize('pressed', ['as it starts', 'later'])
def test_a_thread_that_does_not_end_is_left_behind(pressed: str, tmp_path: Path) -> None:
    """It can wait for the answer of a model, and start a sandbox then. If Ctrl-C comes as it
    starts, the pool has not noted it. What Python does at its end is done all the same."""
    code = """
import atexit, sys, threading, time
from deepgym import cli_interrupt
from deepgym.exceptions import SandboxError
from deepgym.sandboxes import open_now
from deepgym.worker_pool import WorkerPool
@atexit.register
def at_the_end():
    try:
        with open_now.starting():
            print('at the end, one starts')
    except SandboxError:
        print('at the end, none starts')
start = threading.Thread.start
def cut_off(thread):
    start(thread)
    raise KeyboardInterrupt
try:
    with WorkerPool(1) as pool:
        if sys.argv[1] == 'as it starts':
            threading.Thread.start = cut_off
        pool.submit(time.sleep, 600)
        raise KeyboardInterrupt
except KeyboardInterrupt:
    threading.Thread.start = start
    cli_interrupt.end()
"""
    with _running(tmp_path, code, pressed) as process:
        out, said = process.communicate(timeout=_LONG_S)

    assert (process.returncode, said) == (130, '\nInterrupted.\n')
    assert out == 'at the end, none starts\n'


def test_a_session_whose_model_is_thinking_ends_with_its_agent_and_its_folders(
    tmp_path: Path,
) -> None:
    """What the agent has left at work could write there. A process that was forked leaves all of
    it to its parent, and one that was closed before is not closed again."""
    code = """
import atexit, os, subprocess, sys, tempfile, time
@atexit.register
def after_all():
    subprocess.run(f'until ! kill -0 {agent}; do sleep 0.02; done', shell=True, timeout=30)
    print(os.listdir('temp') == [os.path.basename(free)])
from deepgym import cli_interrupt
from deepgym.session import LocalBackend
from deepgym.worker_pool import WorkerPool
tempfile.tempdir = 'temp'
closed, session = LocalBackend(), LocalBackend()
free = closed.exec('pwd', 30).output.strip()
closed.close()
os.mkdir(free)
agent = int(session.exec('sleep 600 > /dev/null 2>&1 & echo $!', 30).output)
if (forked := os.fork()) == 0:
    atexit.unregister(after_all)
    sys.exit()
os.waitpid(forked, 0)
print(session.exec(f'kill -0 {agent} && echo at work', 30).output.strip())
try:
    with WorkerPool(1) as pool:
        pool.submit(time.sleep, 600)
        raise KeyboardInterrupt
except KeyboardInterrupt:
    cli_interrupt.end()
"""
    (tmp_path / 'temp').mkdir()
    with _running(tmp_path, code) as process:
        out, _ = process.communicate(timeout=_LONG_S)

    assert process.returncode == 130
    assert out == 'at work\nTrue\n'


_DELETES_FOR_LONG = """
import os, time
from deepgym import cli_interrupt
from deepgym.sandboxes import open_now
class Box:
    id = 'box-1'
    def delete(self):
        time.sleep(0.2)  # One that comes just before the main thread waits does not end that.
        os.write(1, b'deleting\\n')  # past what Python still holds back
        time.sleep(600)
box = Box()
open_now.add(box)
cli_interrupt.end()
"""
_PASSED_ON = """
import signal, threading, time
from deepgym import cli_interrupt
from deepgym.sandboxes import open_now
class Box:
    id = 'box-1'
    def delete(self):
        time.sleep(0.5)
        open_now.discard(self)
        print('deleted')
def pass_it_on():  # The system may tell any thread of it.
    signal.pthread_kill(threading.get_ident(), signal.SIGINT)
box = Box()
open_now.add(box)
cli_interrupt._ONE_PRESS_S = 2
threading.Timer(0.1, pass_it_on).start()
cli_interrupt.end()
"""
_FULL = """
import os
os.set_blocking(2, False)
try:
    while True:
        os.write(2, bytes(4096))
except BlockingIOError:
    os.set_blocking(2, True)
"""
_HEARS = """
import os, signal
def hear(*_):
    os.write(1, b'heard\\n')
    raise KeyboardInterrupt
signal.signal(signal.SIGINT, hear)
"""


@pytest.mark.parametrize('read', [True, False], ids=['read', 'read by nobody'])
def test_another_ctrl_c_ends_it_at_once_and_names_what_may_still_run(
    read: bool, tmp_path: Path
) -> None:
    with _running(tmp_path, _DELETES_FOR_LONG) as process:
        assert process.stdout.readline() == 'deleting\n'
        first = process.stderr.readline() + process.stderr.readline()
        said = _after_ctrl_c(process, read)

    assert process.returncode == 130 and first == '\nInterrupted. Deleting 1 sandbox.\n'
    assert not read or said == '\nEnded at once.\nThese sandboxes may still run: box-1\n'


def test_one_that_another_program_passes_on_is_the_same_ctrl_c(tmp_path: Path) -> None:
    """It started the command, and the terminal has sent the Ctrl-C to both."""
    with _running(tmp_path, _PASSED_ON) as process:
        printed, said = process.communicate(timeout=_LONG_S)

    assert (process.returncode, printed) == (130, 'deleted\n')
    assert said == '\nInterrupted. Deleting 1 sandbox.\n'


def test_what_was_printed_is_written_while_it_deletes(tmp_path: Path) -> None:
    """Another Ctrl-C would lose it."""
    written = b''

    def all_of_it() -> bool:
        nonlocal written
        if select.select([process.stdout], [], [], 0)[0]:
            written += os.read(process.stdout.fileno(), 4096)
        return b'deleting' in written and b'printed' in written

    with _running(tmp_path, "print('printed')" + _DELETES_FOR_LONG) as process:
        _until(all_of_it)


def test_another_ctrl_c_ends_it_though_a_pager_does_not_read_on(tmp_path: Path) -> None:
    """Its pipe is full then, and whatever is said waits. Python does not hear one that comes just
    before the main thread waits, and a person presses again. The first one heard has to end it."""
    with _running(tmp_path, _HEARS + _FULL + _DELETES_FOR_LONG) as process:
        assert process.stdout.readline() == 'deleting\n'

        def heard() -> bool:
            os.killpg(process.pid, signal.SIGINT)
            return bool(select.select([process.stdout], [], [], 1)[0])

        _until(heard)
        assert process.wait(_LONG_S) == 130
