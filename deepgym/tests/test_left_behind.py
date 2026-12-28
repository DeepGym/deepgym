"""Nothing of an answer goes on once its process has ended, not even in a session of its own. While
the next one starts the run's clock stands still, so nobody may work then."""

from __future__ import annotations

import json

import pytest

from deepgym import DeepGym
from deepgym.models import Environment
from tests.test_isolation import needs_sandbox

_LEAVES = """
import os, sys, time

def leave():
    try:
        if os.fork() == 0:
            os.setsid()
            if os.fork() == 0:
                while True:
                    with open('new', 'w') as file:
                        file.write(str(time.time()))
                    os.replace('new', 'beat')
            os._exit(0)
    except PermissionError:  # as on macOS
        return
    while not os.path.exists('beat'):
        time.sleep(0.01)

def leave_and_end():
    leave()
    os._exit(1)

if __name__ == '__main__':
    leave()
"""
"""An answer that starts a process far away from its own, and ends once that one is at work."""

_LOOKS = """
import json, sys, tempfile, time
from pathlib import Path
from deepgym_solution import SolutionError, load_solution, run_solution

module = None

def script(path):
    assert run_solution(path, cwd=tempfile.mkdtemp()).returncode == 0

def call(path):
    global module
    module = module or load_solution(path)
    try:
        module.leave_and_end()
    except SolutionError:
        pass

def verify(path, test_cases_path=None):
    left, goes_on = 0, 0
    for _ in range(3):
        WAY(path)
        for beat in Path(tempfile.gettempdir()).glob('*/beat'):  # each works in a folder there
            last = beat.read_text()
            time.sleep(0.1)
            left, goes_on = left + 1, goes_on + (beat.read_text() != last)
            beat.unlink()
    details = {'on': sys.platform, 'left behind': left, 'goes on': goes_on}
    return {'score': float(goes_on == 0), 'details': json.dumps(details)}
"""


@pytest.fixture
def dg() -> DeepGym:
    return DeepGym(mode='local')


@needs_sandbox
@pytest.mark.parametrize('way', ['script', 'call'])
def test_nothing_of_an_answer_goes_on_when_it_has_ended(dg: DeepGym, way: str) -> None:
    result = dg.run(Environment(task='t', verifier_code=_LOOKS.replace('WAY', way)), _LEAVES)
    assert result.score == 1.0, result.output + result.stderr
    said = json.loads(result.output)
    # In the sandbox of macOS it can start no process to begin with.
    assert (said['left behind'], said['goes on']) == (0 if said['on'] == 'darwin' else 3, 0)
