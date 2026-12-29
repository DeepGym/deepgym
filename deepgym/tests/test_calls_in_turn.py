"""A verifier may call one module from several threads. The module works on one call at a time, so
each thread waits for its turn, and gets the reply to its own call."""

from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from deepgym import solution_runtime as runtime

_ANSWER = """
import os, time

def double(n, seconds=0):
    time.sleep(seconds)
    return 2 * n

def end():
    os._exit(1)
"""


@pytest.fixture
def answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv('DEEPGYM_CASE_TIMEOUT', '2')
    (path := tmp_path / 'answer.py').write_text(_ANSWER)
    return str(path)


@pytest.mark.parametrize('threads', [2, 8])
def test_each_thread_gets_the_reply_to_its_own_call(answer: str, threads: int) -> None:
    module = runtime.load_solution(answer)
    with ThreadPoolExecutor(threads) as pool:
        said = pool.map(lambda n: module.double(n, 0.03), range(24))
        assert list(said) == [2 * n for n in range(24)]


def test_the_time_of_a_call_begins_with_its_turn(answer: str) -> None:
    module = runtime.load_solution(answer)
    with ThreadPoolExecutor(6) as pool:
        said = pool.map(lambda n: module.double(n, 0.5), range(6))  # 3 seconds, and each has 2
        assert list(said) == [0, 2, 4, 6, 8, 10]


def test_the_threads_share_the_server_that_replaces_one(answer: str) -> None:
    """One call ends the module while others wait. If each of them started it anew, they would mix
    up its replies again."""
    module = runtime.load_solution(answer)

    def call(n: int) -> int | str:
        try:
            return module.end() if n == 5 else module.double(n, 0.01)
        except runtime.SolutionError as exc:
            return str(exc)

    with ThreadPoolExecutor(8) as pool:
        said = list(pool.map(call, range(24)))

    lost = 'the solution process exited during the call'
    assert said == [lost if n == 5 else 2 * n for n in range(24)]


_IN_A_CALL = """
import os, signal, sys, threading, time
from deepgym import solution_runtime as runtime

module = runtime.load_solution(sys.argv[1])

def in_a_call():
    while module._runner._next_id < 2:  # the first one was to load it
        time.sleep(0.01)
"""


def _run(answer: str, script: str) -> None:
    command = [sys.executable, '-W', 'ignore', '-c', _IN_A_CALL + script, answer]
    subprocess.run(command, check=True, timeout=60)


@pytest.mark.skipif(sys.platform == 'win32', reason='no fork there')
def test_a_process_forked_during_a_call_can_call_it_too(answer: str) -> None:
    """It does not have the thread whose turn it was, which could never end that."""
    _run(
        answer,
        """
said = []
thread = threading.Thread(target=lambda: said.append(module.double(1, 1)))
thread.start()
in_a_call()
if not (child := os.fork()):
    os._exit(module.double(2) != 4)
assert os.waitpid(child, 0)[1] == 0
thread.join()
assert said == [2]
""",
    )


@pytest.mark.skipif(sys.platform == 'win32', reason='no fork there')
def test_a_forked_process_leaves_the_server_of_the_verifier_alone(answer: str) -> None:
    """If a thread of the verifier is in poll() in the instant of the fork, then poll() says in the
    forked process for good that the server runs."""
    _run(
        answer,
        """
server = module._runner._proc
server.poll = lambda: None
if not (child := os.fork()):
    os._exit(module.double(2) != 4 or module._runner._proc is server)
del server.poll
assert os.waitpid(child, 0)[1] == 0
assert module.double(3) == 6
assert module._runner._proc is server
""",
    )


@pytest.mark.skipif(sys.platform == 'win32', reason='no fork there')
@pytest.mark.parametrize(
    ('before', 'moment'),
    [('module._runner._dead()', 'runtime._may_yet_start'), ('', 'os.write')],
    ids=['the module is started again', 'it has a part of a call'],
)
def test_a_process_forked_while_that_goes_on_keeps_one_of_its_own(
    answer: str, before: str, moment: str
) -> None:
    _run(
        answer,
        f"""
def forks(*given, real={moment}):
    {moment} = real
    gives = real(*given)
    if not (child := os.fork()):
        os._exit(module.double(2) != 4 or not module._runner._is_own())
    assert os.waitpid(child, 0)[1] == 0
    return gives

{before}
{moment} = forks
assert module.double('x' * 2**20) == 'x' * 2**21
assert {moment} is not forks
""",
    )


@pytest.mark.skipif(sys.platform == 'win32', reason='no such signal there')
def test_a_signal_handler_can_call_it_during_a_call_of_its_own_thread(answer: str) -> None:
    _run(
        answer,
        """
said = []
signal.signal(signal.SIGUSR1, lambda *_: said.append(module.double(2)))
rings = threading.Thread(target=lambda: (in_a_call(), os.kill(os.getpid(), signal.SIGUSR1)))
rings.start()
assert module.double(1, 0.5) == 2  # Its reply came while the handler waited.
assert said == [4]
""",
    )
