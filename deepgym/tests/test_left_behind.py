"""Nothing of an answer goes on once its process has ended, not even in a session of its own. While
the next one starts the run's clock stands still, so nobody may work then."""

from __future__ import annotations

import json
import sys

import pytest

from deepgym import DeepGym
from deepgym.models import Environment
from tests.test_isolation import needs_sandbox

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
