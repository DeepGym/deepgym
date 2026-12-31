"""A program may fork while its threads grade, as a trainer does that starts workers, and so may a
verifier. A child has only the thread that forked, so a lock that another one held would be held
forever."""

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym import solution_runtime

_FORKS = """
import os, threading, time
{names}

def hold():
    with {lock}:
        held.set()
        time.sleep(0.3)

def free():
    # Another thread asks: the one that forked could have it still, and take it twice.
    got = []
    def take():
        got.append(({lock}).acquire(timeout=5))
    thread = threading.Thread(target=take)
    thread.start()
    thread.join()
    return got == [True]

def mine():
    # A new thread can have the number of the one that is gone. An RLock takes it for that one.
    return ({lock}).acquire(timeout=5) and not ({lock}).release()

def fork():
    child = os.fork()
    if child == 0:
        os._exit(0 if {in_child} else 1)
    assert os.waitpid(child, 0)[1] == 0

held = threading.Event()
threading.Thread(target=hold).start()
held.wait()
fork()
{then}
"""
_MODULES = {
    'the look at the file system': ('from deepgym import judge', 'judge._in_turn'),
    'the folder of all runs': ('from deepgym import judge', 'judge._runs_root_lock'),
    'the watcher': ('from deepgym import process_groups', 'process_groups._lock'),
    'the clock of a verifier': (
        'from deepgym import solution_runtime',
        'solution_runtime._clock._lock',
    ),
    'the open sandboxes': ('from deepgym.sandboxes import open_now', 'open_now._changed'),
}
_IMAGES = {
    'a registry': (
        'from deepgym.sandboxes import registry',
        "registry._locks.setdefault('x', threading.Lock())",
    ),
    'an E2B build': ('from deepgym.sandboxes.e2b import images', "images._build_lock('x')"),
}


def _forks(names: str, lock: str, in_child: str = 'mine() and free()', then: str = '') -> None:
    script = _FORKS.format(names=names, lock=lock, in_child=in_child, then=then)
    subprocess.run([sys.executable, '-W', 'ignore', '-c', script], check=True, timeout=60)


@pytest.mark.parametrize(('names', 'lock'), _MODULES.values(), ids=_MODULES)
def test_a_child_does_not_wait_for_a_thread_that_it_does_not_have(names: str, lock: str) -> None:
    _forks(names, lock, then='assert free()')


@pytest.mark.parametrize(('names', 'lock'), _MODULES.values(), ids=_MODULES)
def test_a_signal_handler_may_fork_while_its_thread_has_the_lock(names: str, lock: str) -> None:
    _forks(names, lock, in_child='True', then=f'with {lock}: fork()\nassert free()')


@pytest.mark.parametrize(('names', 'lock'), _IMAGES.values(), ids=_IMAGES)
def test_a_child_begins_without_the_locks_of_images(names: str, lock: str) -> None:
    """Another thread may hold one for as long as an image is built."""
    if 'e2b' in names:
        pytest.importorskip('e2b')
    _forks(names, lock)


@pytest.mark.parametrize('before', ['judge.local_runs_root()', ''], ids=['after a run', 'before'])
def test_a_child_makes_its_own_folder_for_runs_and_removes_that_alone(before: str) -> None:
    """Every later run of the parent failed, as the child had removed the folder of both."""
    script = f"""
import os, sys
from deepgym import judge
{before}
here, there = os.pipe()
child = os.fork()
own = judge.local_runs_root()
if child == 0:
    os.write(there, own.encode())
    sys.exit()
assert os.waitpid(child, 0)[1] == 0
theirs = os.read(here, 1000).decode()
assert own != theirs and os.path.isdir(own) and not os.path.exists(theirs)
print(own)
"""
    command = [sys.executable, '-W', 'ignore', '-c', script]
    ran = subprocess.run(command, check=True, timeout=60, capture_output=True, text=True)
    assert not Path(ran.stdout.strip()).exists()


def test_the_clock_of_a_verifier_goes_on_while_a_fork_waits_for_a_start() -> None:
    script = """
import os, threading, time
from deepgym import solution_runtime as runtime

def start():
    with runtime._start_lock:
        starts.set()
        in_time.append(looked.wait(10))

def look():
    time.sleep(0.2)  # The fork waits by then.
    with runtime._clock._lock:
        looked.set()

starts, looked, in_time = threading.Event(), threading.Event(), []
threads = [threading.Thread(target=start), threading.Thread(target=look)]
threads[0].start()
starts.wait()
threads[1].start()
if not (child := os.fork()):
    os._exit(0)
os.waitpid(child, 0)
for thread in threads:
    thread.join()
assert in_time == [True]
"""
    subprocess.run([sys.executable, '-W', 'ignore', '-c', script], check=True, timeout=60)


def test_what_a_verifier_tells_its_watcher_waits_in_no_buffer() -> None:
    """A buffer has a lock of its own, which no fork waits for."""
    solution_runtime._start_watcher()
    assert isinstance(solution_runtime._watcher.stdin, io.RawIOBase)


_HOLDS = {
    'a start': """
import _posixsubprocess
start = slow(_posixsubprocess.fork_exec)
_posixsubprocess.fork_exec = subprocess._fork_exec = start  # Python 3.10 uses the first name.
os.posix_spawn = slow(os.posix_spawn)  # Python 3.13 and later start some programs with it.
""",
    'the first use of tempfile': (
        'tempfile._get_default_tempdir = slow(tempfile._get_default_tempdir)'
    ),
    'an import': """
import ast, fcntl, hashlib
from importlib.machinery import ModuleSpec
load = slow(lambda module: None)
those = {name: sys.modules.pop(name) for name in ('ast', 'fcntl', 'hashlib')}
loader = types.SimpleNamespace(create_module=lambda spec: those[spec.name], exec_module=load)
find = lambda name, *_: ModuleSpec(name, loader) if name in those else None
sys.meta_path.insert(0, types.SimpleNamespace(find_spec=find))
""",
}
"""How to hold a thread there. A program that starts by fork_exec has a pipe then that Popen waits
for."""
_FORKS_DURING_IT = """
import os, select, subprocess, sys, tempfile, threading, time, types
from deepgym import solution_runtime as runtime

def slow(real):
    def held(*given, **more):
        done = real(*given, **more)
        begun.set()
        forks.wait(10)
        time.sleep(0.3)  # The fork has begun by then.
        return done
    return held

begun, forks = threading.Event(), threading.Event()
runtime._filter = lambda: b'for bwrap'
{holds}
thread = threading.Thread(target=lambda: runtime.{it})
thread.start()
assert begun.wait(10)
hears, says = os.pipe()
forks.set()
if not (child := os.fork()):
    runtime.{it}
    runtime._start_watcher()
    runtime._kill(runtime._popen(['bwrap'], start_new_session=True))
    os.write(says, b'1')
    time.sleep(60)
    os._exit(0)
works = select.select([hears], [], [], 10)[0] == [hears]
thread.join(10)
goes_on = not thread.is_alive()
os.kill(child, 9)
assert works and goes_on, (works, goes_on)
"""


@pytest.mark.skipif(sys.platform != 'linux', reason='only in a Linux sandbox')
@pytest.mark.parametrize(
    ('kind', 'holds', 'it'),
    [
        ('none', 'a start', '_preflight()'),
        ('none', 'a start', "_popen(['bwrap'])"),
        ('bwrap', 'a start', "_popen(['bwrap'])"),
        ('none', 'a start', '_start_watcher()'),
        ('bwrap', 'a start', '_loopback(1).__enter__()'),
        ('user', 'a start', "_popen(['bwrap'])"),
        ('user', 'a start', '_sweep_solver_user()'),
        ('none', 'the first use of tempfile', '_scratch_dir()'),
        ('none', 'the first use of tempfile', '_output_file()'),
        ('none', 'an import', '_output_file()'),
        ('none', 'an import', "file_witness_id('solution.py', b'')"),
        ('none', 'an import', "solution_source(runtime.__file__, 'lock_over_forks')"),
    ],
)
def test_a_worker_that_a_verifier_forks_during_it_can_start_solutions(
    tmp_path: Path, kind: str, holds: str, it: str
) -> None:
    """And no thread of the verifier waits for the end of that worker."""
    for program in ('bash', 'bwrap'):  # stand-ins, so that nothing here ends anything else
        (tmp_path / program).write_text('#!/bin/sh\n')
        (tmp_path / program).chmod(0o755)
    prefix = [sys.executable, '-c', 'pass']  # A launcher that starts nothing, for the same reason.
    given = {
        'PATH': f'{tmp_path}:{os.environ["PATH"]}',
        'TMPDIR': str(tmp_path),
        'DEEPGYM_ISOLATION': json.dumps({'kind': kind, 'prefix': prefix}),
        'DEEPGYM_NOTES': str(tmp_path),
        'DEEPGYM_BEGAN': '100.0',
    }
    script = _FORKS_DURING_IT.format(holds=_HOLDS[holds], it=it)
    subprocess.run([sys.executable, '-c', script], env=os.environ | given, check=True, timeout=60)


@pytest.mark.parametrize(
    ('it', 'size'),
    [
        *(('_give_input', 9), ('_watch_group', 9)),
        *(('_inputs.add', 10**6), ('_feed', 10**6), ('_inputs.discard', 10**6)),
    ],
)
def test_a_script_gets_the_end_of_its_input_while_a_forked_process_lives(
    tmp_path: Path, it: str, size: int
) -> None:
    """Whether the fork comes before the input is written or after it. A pipe holds a small one by
    itself, so the script has its end even if the forked process never gets a CPU. One that is too
    large for that may be noted then, be on its way, or be closed."""
    (tmp_path / 'solution.py').write_text('import sys; print(len(sys.stdin.read()))')
    script = f"""
import os, sys, threading, time
if {size < 10**6}:
    os.register_at_fork(after_in_child=lambda: time.sleep(60))  # before what the runtime does then
from deepgym import solution_runtime as runtime

def slow(*args):
    if {it == '_inputs.discard'}:
        real(*args)
    begun.set()
    forks.wait(10)
    time.sleep(0.3)  # The fork has begun by then.
    if {it != '_inputs.discard'}:
        return real(*args)

real, runtime.{it} = runtime.{it}, slow
begun, forks, ran = threading.Event(), threading.Event(), []
run = lambda: ran.append(runtime.run_solution(sys.argv[1], input='x' * {size}, timeout=10))
thread = threading.Thread(target=run)
thread.start()
assert begun.wait(10)
forks.set()
if not (child := os.fork()):
    time.sleep(60)
    os._exit(0)
thread.join()
os.kill(child, 9)
assert [each.stdout for each in ran] == ['{size}\\n']
"""
    command = [sys.executable, '-W', 'ignore', '-c', script, str(tmp_path / 'solution.py')]
    given = {'TMPDIR': str(tmp_path), 'DEEPGYM_ISOLATION': json.dumps({'kind': 'none'})}
    subprocess.run(command, env=os.environ | given, check=True, timeout=60)


def test_a_forked_process_may_use_the_number_of_an_input_for_another_file(tmp_path: Path) -> None:
    script = """
import os, sys
from deepgym import solution_runtime as runtime

runtime._inputs.add(pipe := open(os.pipe()[1], 'wb'))
if not os.fork():
    own = os.open(sys.argv[1], os.O_CREAT | os.O_WRONLY)
    assert own != pipe.fileno()  # It gets that number only if the verifier says so.
    os.dup2(own, pipe.fileno())
    if not os.fork():
        os.write(pipe.fileno(), b'its own')
        os._exit(0)
os.wait()
"""
    own = tmp_path / 'own'
    subprocess.run([sys.executable, '-W', 'ignore', '-c', script, str(own)], check=True, timeout=60)
    assert own.read_text() == 'its own'
