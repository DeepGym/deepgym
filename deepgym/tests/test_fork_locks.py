"""A program may fork while its threads grade, as a trainer does that starts workers. A child has
only the thread that forked, so a lock that another one held would be held forever."""

import subprocess
import sys
from pathlib import Path

import pytest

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
