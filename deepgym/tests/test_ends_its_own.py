"""In a container and in the cloud all processes of an answer share a user, and what one of them has
left when it ends is found by that user. The others that the verifier has at work must go on.

This is with the real sweep. No other user is here to have, so a verifier runs as the first process
of a PID namespace, and what it starts as itself. It is the one that a signal to all does not reach.
Whom each sweep spares is in ``test_those_at_work.py``."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym.judge import RUNTIME_SOURCE, local_isolation_kind

needs_bwrap = pytest.mark.skipif(
    sys.platform != 'linux' or local_isolation_kind() != 'bwrap', reason='needs bwrap'
)

_ANSWER = """
import os, sys, threading, time
from subprocess import PIPE, Popen

class Count:
    n = 0

    def __init__(self, alone='setpgrp'):
        self.helper = Popen(['cat'], stdin=PIPE, stdout=PIPE, preexec_fn=getattr(os, alone))

    def up(self):
        self.n += 1
        self.helper.stdin.write(b'%d\\n' % self.n)
        self.helper.stdin.flush()
        return int(self.helper.stdout.readline())

def beat():
    with open(f'beat-{os.getpid()}', 'w') as file:
        file.write(str(time.time()))
    os.replace(file.name, 'beat')

def leave():
    if os.fork() == 0:
        os.setsid()
        if os.fork():
            os._exit(0)
        while True:
            beat()
    while not os.path.exists('beat'):
        time.sleep(0.01)
    return os.path.abspath('beat')

def leave_and_end():
    def end():
        while not os.path.exists('heard'):  # which the verifier writes, when it has the answer
            time.sleep(0.01)
        os._exit(0)
    beat = leave()
    threading.Thread(target=end).start()
    return beat

if __name__ == '__main__':
    if 'leaves' in sys.argv:
        leave()
    while 'stays' in sys.argv:
        beat()
    print(input())
"""
_VERIFIER = """
import json, multiprocessing, os, time
from concurrent.futures import ThreadPoolExecutor
import deepgym_solution as runtime
from deepgym_solution import load_solution, run_solution

assert os.getpid() == 1  # or a signal to all would reach every process of whoever tests this
runtime._start_watcher, runtime._watch_group = lambda: None, lambda group: None  # one would end too

def script(n, *args, **options):
    return run_solution('answer.py', args, input=str(n), **options).stdout == f'{n}\\n'

def goes_on(beat='beat'):  # Only a beat that begins after the question counts.
    asked, end = time.time(), time.monotonic() + 2  # On a busy machine it may take a while.
    while (old := float(open(beat).read()) < asked) and time.monotonic() < end:
        time.sleep(0.01)
    return not old

"""


def _verify(folder: Path, body: str) -> object:
    """What *body*, the lines of a verifier, has as ``said`` at its end."""
    (folder / 'deepgym_solution.py').write_text(RUNTIME_SOURCE)
    (folder / 'answer.py').write_text(_ANSWER)
    (folder / 'verifier.py').write_text(f'{_VERIFIER}{body}\nprint(json.dumps(said))\n')
    (notes := folder / 'notes').mkdir()
    alone = ['bwrap', '--dev-bind', '/', '/', '--proc', '/proc', '--unshare-pid', '--as-pid-1']
    variables = {
        'DEEPGYM_ISOLATION': json.dumps({'kind': 'user', 'prefix': []}),
        'DEEPGYM_NOTES': str(notes),
        'DEEPGYM_BEGAN': '100.0',
        'TMPDIR': str(folder),
    }
    ran = subprocess.run(
        [*alone, '--die-with-parent', sys.executable, 'verifier.py'],
        cwd=folder,
        env={'PATH': os.environ['PATH'], **variables},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert ran.returncode == 0, ran.stderr
    return json.loads(ran.stdout)


@needs_bwrap
@pytest.mark.parametrize('alone', ['setpgrp', 'setsid'])
def test_the_end_of_a_script_leaves_a_module_and_its_objects_at_work(
    tmp_path: Path, alone: str
) -> None:
    """And what they have started, *alone* in a group or in a session."""
    body = f"""
count = load_solution('answer.py').Count({alone!r})
said = [(count.up(), script(n)) for n in range(3)]
"""
    assert _verify(tmp_path, body) == [[1, True], [2, True], [3, True]]


@needs_bwrap
def test_scripts_in_threads_do_not_end_each_other(tmp_path: Path) -> None:
    body = """
with ThreadPoolExecutor(4) as pool:
    said = list(pool.map(script, range(12)))
"""
    assert _verify(tmp_path, body) == [True] * 12


_FORKS_ON = """
import os
ended = iter([['4194304']])  # no process has such a number
real = os.listdir
os.listdir = lambda path: next(ended, None) or real(path)
"""
"""As if the one left were another process by then than the one in the first list of them."""


@needs_bwrap
@pytest.mark.parametrize('first', ['', _FORKS_ON], ids=['stays', 'forks'])
def test_what_a_script_leaves_ends_beside_a_module_too(tmp_path: Path, first: str) -> None:
    body = f"""
runtime._KILL_ALL_BUT = {first!r} + runtime._KILL_ALL_BUT
count = load_solution('answer.py').Count()
said = [script(1, 'leaves', cwd=os.getcwd()), goes_on(), count.up()]
"""
    assert _verify(tmp_path, body) == [True, False, 1]


@needs_bwrap
def test_so_does_the_script_of_a_worker_that_the_verifier_killed(tmp_path: Path) -> None:
    """As with a time limit of its own for each case."""
    body = """
count, fork = load_solution('answer.py').Count(), multiprocessing.get_context('fork')
worker = fork.Process(target=script, args=(1, 'stays'), kwargs={'cwd': os.getcwd()})
worker.start()
while not os.path.exists('beat'):
    time.sleep(0.01)
worker.kill()
worker.join()
said = [goes_on(), script(2), goes_on(), count.up()]
"""
    assert _verify(tmp_path, body) == [True, True, False, 1]


@needs_bwrap
def test_so_does_what_a_module_leaves_that_ends_by_itself(tmp_path: Path) -> None:
    body = """
ended, other = load_solution('answer.py'), load_solution('answer.py')
beat = ended.leave_and_end()
open(os.path.join(os.path.dirname(beat), 'heard'), 'w').close()
while ended._runner._proc.poll() is None:
    time.sleep(0.01)
said = [goes_on(beat), script(1), goes_on(beat), other.Count().up()]
"""
    assert _verify(tmp_path, body) == [True, True, False, 1]


@needs_bwrap
def test_a_daemon_stays_until_a_script_ends_while_modules_come_and_go(tmp_path: Path) -> None:
    """Nobody can tell whose it is: one may use it that the verifier still has, or the next one."""
    body = """
daemons = [load_solution('answer.py').leave()]
load_solution('answer.py')  # with nothing else at work, and the first one ends
kept = load_solution('answer.py')
daemons.append(kept.leave())
said = [load_solution('answer.py').Count().up() for _ in range(3)]
said += [[goes_on(beat) for beat in daemons], kept.Count().up()]
said += [script(1), [goes_on(beat) for beat in daemons], kept.Count().up()]
"""
    said = [1, 1, 1, [True, True], 1, True, [False, False], 1]
    assert _verify(tmp_path, body) == said
