"""Live: a verifier in a container is interrupted at any moment of a script. In 240 of them its
signal handler runs the answer, or raises beside two workers. Or its workers are killed.

Opt in with DEEPGYM_LIVE_PROVIDERS=docker. The moments that are known to be hard are in
``test_one_by_one.py``, which needs no container."""

from __future__ import annotations

import pytest

from deepgym import DeepGym
from deepgym.models import Environment
from tests.live_providers import needs_live

pytestmark = needs_live('docker')

_ANSWER = """
import time

n = int(input())
time.sleep(0.15 * (n % 7 == 3))
print(n + 1)
"""
_HEAD = """
import json, multiprocessing, os, random, signal, statistics, sys, time
from deepgym_solution import SolutionError, run_solution

fork = multiprocessing.get_context('fork')

class CutOff(Exception):
    pass

def right(n):
    try:
        return run_solution(sys.argv[1], input=f'{n}\\n', timeout=15).stdout == f'{n + 1}\\n'
    except SolutionError:
        return False

def goes_on(told, stop):
    seen = []
    while not stop.is_set():
        seen.append(right(len(seen)))
    told.put(seen)

def rings(times, handler):
    \"\"\"Run a script as often as that. Each time an alarm goes off a little later in it.\"\"\"
    took = []
    for n in range(6):
        began = time.monotonic()
        right(n)
        took.append(time.monotonic() - began)
    signal.signal(signal.SIGALRM, handler)
    for n in range(times):
        try:  # The alarm can go off in the very line that sets it.
            signal.setitimer(signal.ITIMER_REAL, max(0.0005, statistics.median(took) * n / times))
            said = right(n)
            signal.setitimer(signal.ITIMER_REAL, 0)
        except CutOff:
            continue
        yield said

def end(seen):
    print(json.dumps({'score': sum(seen) / len(seen), 'passed': all(seen), 'details': str(seen)}))
"""


def _share_of_right_ones(verifier: str) -> float:
    env = Environment(
        task='Print n + 1.',
        image='python:3.12-slim',
        verifier_code=_HEAD + verifier,
        verifier_mode='script',
        timeout=120,
    )
    result = DeepGym(mode='docker').run(env, _ANSWER)
    assert result.error_type is None, result.stderr
    return result.score


@pytest.mark.parametrize(
    'handler',
    [
        'def handler(*_):\n    seen.append(right(1000))\n',
        """
def handler(*_):
    if not (child := os.fork()):
        os._exit(not right(2000))
    seen.append(os.waitpid(child, 0)[1] == 0)
""",
    ],
    ids=['itself', 'in a process that it forks'],
)
def test_its_signal_handler_runs_the_answer(handler: str) -> None:
    """An alarm in the middle of a start or an end may still cost a script there: 1 or 2 in 100,
    and up to 10 on a busy machine. If the end of a script didn't spare the others, more than 20."""
    verifier = f'{handler}\nseen = []\nseen += rings(120, handler)\nend(seen)'
    assert _share_of_right_ones(verifier) > 0.85


def test_its_alarm_raises_while_two_workers_run_the_answer() -> None:
    assert (
        _share_of_right_ones("""
def handler(*_):
    raise CutOff

told, stop = fork.Queue(), fork.Event()
workers = [fork.Process(target=goes_on, args=(told, stop)) for _ in range(2)]
for worker in workers:
    worker.start()
try:
    seen = [*rings(240, handler)]
finally:
    stop.set()  # They would work on for good otherwise.
for worker in workers:
    seen += told.get(timeout=30)
end(seen)
""")
        == 1.0
    )


def test_its_workers_are_killed_beside_one_that_runs_the_answer() -> None:
    assert (
        _share_of_right_ones("""
told, stop = fork.Queue(), fork.Event()
fork.Process(target=goes_on, args=(told, stop)).start()
seen = []
try:
    for n in range(60):
        worker = fork.Process(target=goes_on, args=(told, fork.Event()))
        worker.start()
        time.sleep(random.random() * 0.12)
        worker.kill()
        worker.join()
        seen.append(right(n))
finally:
    stop.set()
seen += told.get(timeout=30)
end(seen)
""")
        == 1.0
    )
