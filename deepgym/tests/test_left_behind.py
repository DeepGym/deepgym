"""Nothing of an answer goes on once its process has ended, not even in a session of its own. While
the next one starts the run's clock stands still, so nobody may work then."""

from __future__ import annotations

import json
import sys

import pytest

from deepgym import DeepGym
from deepgym.models import Environment
from tests.test_isolation import needs_sandbox
from tests.test_one_sandbox import needs_bwrap

_LEAVES = """
import os, sys, time

def work():
    while True:
        with open('new', 'w') as file:
            file.write(str(time.time()))
        os.replace('new', 'beat')

def leave():
    try:
        if os.fork() == 0:
            os.setsid()
            os.closerange(0, 64)
            if os.fork() == 0:
                work()
            os._exit(0)
    except PermissionError:  # as on macOS
        return
    while not os.path.exists('beat'):
        time.sleep(0.01)

def leave_and_end():
    leave()
    os._exit(1)

if __name__ == '__main__':
    globals()[sys.argv[1]]()
"""
"""An answer that starts a process far away from its own, and ends once that one is at work. Or it
works by itself until the judge ends it."""

_LOOKS = """
import json, os, subprocess, sys, tempfile, time
from pathlib import Path
from deepgym_solution import (
    SolutionError, _clock, _isolation, case_timeout, load_solution, run_solution,
)

module, started = None, _clock.started

def script(path, does):
    run_solution(path, [does], cwd=tempfile.mkdtemp())

def call(path, does):
    global module
    module = module or load_solution(path)
    getattr(module, does)()

def slows_its_end(meter):
    # Linux ends all in this sandbox by its first process, which gets its CPU after a busy program.
    first = int(Path(f'/proc/{meter.root}/task/{meter.root}/children').read_text())
    os.sched_setaffinity(first, cpu)
    os.sched_setscheduler(first, os.SCHED_IDLE, os.sched_param(0))
    started(meter)

def verify(path, test_cases_path=None):
    if _isolation()['kind'] != 'bwrap':
        return look(path)
    global cpu
    cpu, _clock.started = {min(os.sched_getaffinity(0))}, slows_its_end
    busy = f'import os\\nos.sched_setaffinity(0, {cpu})\\nwhile True: pass'
    program = subprocess.Popen([sys.executable, '-c', busy])
    if 'DOES' == 'leave_and_end':  # then this shares it too, with all that it starts
        os.sched_setaffinity(0, cpu)
    try:
        return look(path)
    finally:
        program.kill()

def look(path):
    rounds, left, goes_on, limit = 0, 0, 0, 0.5
    while rounds < 3:
        try:
            with case_timeout(limit):
                WAY(path, 'DOES')
        except SolutionError:
            pass
        ended = time.time()
        time.sleep(0.1)
        beats = [*Path(tempfile.gettempdir()).glob('*/beat')]  # each works in a folder there
        for beat in beats:
            left, goes_on = left + 1, goes_on + (float(beat.read_text()) > ended)
            beat.unlink()
        if beats or NONE:
            rounds += 1
        else:  # its time was over before it had begun to work: there is nothing to look at
            limit *= 2
    details = {'left behind': left, 'goes on': goes_on}
    return {'score': float(goes_on == 0), 'details': json.dumps(details)}
"""


@pytest.fixture
def dg() -> DeepGym:
    return DeepGym(mode='local')


@needs_sandbox
@pytest.mark.parametrize(
    ('way', 'does'),
    [('script', 'leave'), ('call', 'leave_and_end'), ('script', 'work'), ('call', 'work')],
)
def test_nothing_of_an_answer_goes_on_when_it_has_ended(dg: DeepGym, way: str, does: str) -> None:
    # In the sandbox of macOS it can start no process to begin with.
    none = sys.platform == 'darwin' and does != 'work'
    verifier = _LOOKS.replace('WAY', way).replace('DOES', does).replace('NONE', str(none))
    result = dg.run(Environment(task='t', verifier_code=verifier), _LEAVES)
    assert result.score == 1.0, result.output + result.stderr
    said = json.loads(result.output)
    assert (said['left behind'], said['goes on']) == (0 if none else 3, 0)


_LEAVES_MORE = """
import os, signal, threading, time

def beat():
    new = f'new{os.getpid()}'
    with open(new, 'w') as file:
        file.write(str(time.time()))
    os.replace(new, 'beat')

def work():
    while True:
        beat()

def apart():
    if os.fork():
        return False
    os.setsid()
    os.closerange(0, 64)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    return True

def a_hundred():
    for _ in range(100):
        if apart():
            work()

def one_after_the_other():
    if apart():
        while not os.fork():
            beat()
        os._exit(0)

def one_that_stands_still_at_times():
    if apart():
        it = os.getpid()
        if os.fork():
            while True:
                beat()
                os.kill(it, signal.SIGSTOP)
        while True:
            os.kill(it, signal.SIGCONT)

def one_without_its_first_thread():
    if apart():
        threading.Thread(target=work).start()
        import ctypes
        ctypes.CDLL(None).syscall({'x86_64': 60, 'aarch64': 93}[os.uname().machine], 0)
"""
"""An answer that leaves more than one process that works, or an odd one."""

_ENDS_THEM = """
import json, os, signal, tempfile, time
from pathlib import Path
import deepgym_solution as runtime

def verify(path, test_cases_path=None):
    module = runtime.load_solution(path)
    module.LEAVES()
    while not (beats := [*Path(tempfile.gettempdir()).glob('*/beat')]):
        time.sleep(0.01)
    [server] = runtime._modules
    # Linux ends all in a sandbox by its first process, once bwrap has ended. Neither does a thing.
    os.kill(server._meter.process_1[0], signal.SIGSTOP)
    bwrap, kill, runtime._kill = server._proc, runtime._kill, lambda proc, alone=False: None
    server._dead()
    ended = time.time()
    time.sleep(0.1)
    goes_on = any(float(beat.read_text()) > ended for beat in beats)
    kill(bwrap)
    return {'score': float(not goes_on), 'details': json.dumps({'goes on': goes_on})}
"""


@needs_bwrap
@pytest.mark.parametrize(
    'leaves',
    [
        'a_hundred',
        'one_after_the_other',
        'one_that_stands_still_at_times',
        'one_without_its_first_thread',
    ],
)
def test_the_judge_ends_what_the_system_has_not(dg: DeepGym, leaves: str) -> None:
    verifier = _ENDS_THEM.replace('LEAVES', leaves)
    result = dg.run(Environment(task='t', verifier_code=verifier), _LEAVES_MORE)
    assert result.score == 1.0, result.output + result.stderr
