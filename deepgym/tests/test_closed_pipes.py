"""Each end of a module closes its pipes. Python warns of a file that it has to close itself, at any
later moment. If a verifier runs pytest with warnings as errors, whichever test is running then
fails, and a right answer loses its points."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_ANSWER = """
import os, sys, threading, time

def up():
    return 1

def hang():
    time.sleep(60)

def end():
    os._exit(3)

def end_soon():
    threading.Timer(0.1, os._exit, [0]).start()

if __name__ == '__main__':
    print(len(sys.stdin.read()))
"""
_VERIFIER = """
import _thread, atexit, gc, os, signal, sys, time, warnings
from contextlib import suppress
from deepgym import solution_runtime as runtime
from deepgym.solution_runtime import SolutionError, case_timeout, load_solution, run_solution

# All modules have ended by then, and so have the threads that read from them.
def wait_for_them():
    while _thread._count():
        time.sleep(0.01)

atexit.register(wait_for_them)
warnings.simplefilter('error')
path, popen = sys.argv[1], runtime._popen

def start(command):  # in place of the launcher
    runtime._popen = lambda argv, **options: popen(command, **options)

"""
_WAYS = {
    'let go of': 'for _ in range(3): load_solution(path)',
    'in a cycle': """
case = [load_solution(path)]
case.append(case)
del case
gc.collect()
load_solution(path)
""",
    "at the verifier's end": 'module = load_solution(path)',
    'past its limit': """
module = load_solution(path)
with case_timeout(0.5), suppress(TimeoutError):
    module.hang()
assert module.up() == 1
""",
    'that another thread ends too': """
module, kill = load_solution(path), runtime._kill

def meanwhile(proc, **options):
    kill(proc, **options)
    proc.stdin.close()
    module._runner._proc = None

runtime._kill = meanwhile
with case_timeout(0.5), suppress(TimeoutError):
    module.hang()
assert module.up() == 1
""",
    "whose end the verifier's alarm cuts off": """
module, kill = load_solution(path), runtime._kill

def ring(*_, **__):
    runtime._kill = kill
    raise TimeoutError

runtime._kill = ring
with case_timeout(0.5):
    for call in module.hang, module.up:  # It still hangs at the second one, and ends then.
        with suppress(TimeoutError):
            call()
assert module.up() == 1
""",
    'by itself in a call': """
module = load_solution(path)
with suppress(SolutionError):
    module.end()
assert module.up() == 1
""",
    'by itself between two calls': """
module = load_solution(path)
module.end_soon()
while module._runner._proc.poll() is None:
    time.sleep(0.01)
assert module.up() == 1
""",
    'that does not load': """
with open(path, 'w') as file:
    file.write('1 +')
with suppress(SyntaxError):
    load_solution(path)
""",
    'whose launcher fails': """
start(['sh', '-c', 'echo for this reason >&2; exit 1'])
try:
    load_solution(path)
except runtime.LaunchError as exc:
    assert 'for this reason' in str(exc)
""",
    'that no thread can read from': """
def full(*_):
    raise RuntimeError("can't start new thread")

_thread.start_new_thread = full
with suppress(runtime.LaunchError):
    load_solution(path)
""",
    "that the verifier's alarm cuts off": """
def ring(*_):
    raise TimeoutError

start(['sleep', '60'])
signal.signal(signal.SIGALRM, ring)
signal.setitimer(signal.ITIMER_REAL, 0.5)
with suppress(TimeoutError):
    load_solution(path)
""",
    'a script': "assert run_solution(path, input='x' * 100_000).stdout == '100000\\n'",
}


@pytest.mark.parametrize('way', _WAYS.values(), ids=_WAYS)
def test_no_end_leaves_a_pipe_open(tmp_path: Path, way: str) -> None:
    (answer := tmp_path / 'answer.py').write_text(_ANSWER)
    command = [sys.executable, '-c', _VERIFIER + way, str(answer)]
    run = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert run.returncode == 0 and 'Exception ignored' not in run.stderr, run.stderr
