"""Whom the program ends that kills all of an answer but those at work: ``_KILL_ALL_BUT``. It sees
processes here that are made up, and can end none."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from deepgym import solution_runtime as runtime

pytestmark = pytest.mark.skipif(sys.platform != 'linux', reason='only in a Linux sandbox')

# Processes that are made up, by number: the session of each, and which one started it. Number 10 is
# at work, 5 is its launcher, and None stands for what may not be read. Then 20 is the one to test,
# and 7 is who ends them. To look at 3 would only take time, since it is another user's.
_MADE_UP = """
import io, json, os, sys
there = {1: (1, 0), 3: (3, 1), 5: (5, None), 7: (7, 5), 10: (10, 5), 11: (10, 10), 12: (12, 11)}
there |= {15: (15, 1), 20: json.loads(sys.argv.pop())}
ended, os.getpid = [], lambda: 7
def look(pid):
    if pid not in there:
        raise ProcessLookupError
    return there[pid]
def open(path, mode):
    if (parent := look(pid := int(path.split('/')[2]))[1]) is None:
        raise FileNotFoundError
    if pid == 3:
        raise ValueError('not ours')
    return io.BytesIO(b'7 (a) b) S %d 7 7' % parent)
def kill(pid, signal):
    if pid in (1, 3, 5):
        raise PermissionError
    if signal:
        ended.append(pid)
os.listdir, os.getsid, os.kill = lambda path: [*map(str, there)], lambda pid: look(pid)[0], kill
"""


@pytest.mark.parametrize(
    ('session', 'started_by', 'ends'),
    [
        pytest.param(10, 11, False, id='in a session at work'),
        pytest.param(20, 11, False, id='a helper in a session of its own'),
        pytest.param(20, 12, False, id='started by such a helper'),
        pytest.param(20, 1, True, id='left behind'),
        pytest.param(20, 15, True, id='started by one that was left behind'),
        pytest.param(20, 99, True, id='started by one that has just ended'),
        pytest.param(20, 5, True, id='started by one that may not be read'),
    ],
)
def test_whom_an_end_beside_others_ends(session: int, started_by: int, ends: bool) -> None:
    code = f'{_MADE_UP}{runtime._KILL_ALL_BUT}print(ended)'
    argv = [sys.executable, '-I', '-S', '-c', code, '5', '10', json.dumps([session, started_by])]
    done = subprocess.run(argv, capture_output=True, text=True, timeout=30)
    assert (done.stdout, done.stderr) == (f'{[20, 15] if ends else [15]}\n', '')  # the newest first


def test_an_end_gives_up_on_one_that_forks_faster_than_it_is_ended() -> None:
    forks_on = """
def one_more(path):
    there[len(there) + 99] = (20, 1)
    return [*map(str, there)]
os.listdir = one_more
"""
    code = f'{_MADE_UP}{forks_on}{runtime._KILL_ALL_BUT}print(len(ended) > 2)'
    argv = [sys.executable, '-I', '-S', '-c', code, '0.2', '10', '[20, 1]']
    done = subprocess.run(argv, capture_output=True, text=True, timeout=30)
    assert (done.stdout, done.stderr) == ('True\n', '')
