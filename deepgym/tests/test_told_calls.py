"""The processes of a verifier tell each other when their solutions are in a call. What the clock
makes of that is in test_clock_for_cases.py."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepgym import DeepGym, solution_runtime
from deepgym.models import Environment


def test_nobody_goes_by_the_calls_that_an_earlier_process_has_noted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Process 5 is still the one that began at 100, and has solution 8, but 9 is not its child any
    more. Another process has the number 6 now, and 7 has ended. This one knows of its own calls."""
    monkeypatch.setitem(solution_runtime._TOLD, 'DEEPGYM_NOTES', str(tmp_path))
    monkeypatch.setitem(solution_runtime._TOLD, 'DEEPGYM_BEGAN', '1.5')
    names = ['5-100-8', '5-100-9', '6-100-10', '7-100-11', f'{os.getpid()}-100-12']
    notes = [tmp_path / f'.asked-1.5-{name}' for name in names]
    for until, note in enumerate(notes):
        note.touch()
        os.utime(note, (0, until))
    parent_and_since = {5: ('1', '100'), 6: ('1', '200'), 8: ('5', '110'), 9: ('1', '120')}
    stats = {
        pid: ['S', parent, *[''] * 17, since] for pid, (parent, since) in parent_and_since.items()
    }

    told = solution_runtime._notes_of_others('asked')
    assert solution_runtime._calls_of_others(told, stats) == {5: {8: 0}}
    assert [note.exists() for note in notes] == [True, True, False, False, True]


def test_only_a_call_that_lasts_is_told_of_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The start of a solution counts as a call that lasts."""
    now, told, waits = 100.0, [], []
    monkeypatch.setattr(solution_runtime, 'time', SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(solution_runtime, '_clock', clock := solution_runtime._Clock())
    monkeypatch.setattr(clock, 'pause', lambda: 0.05)
    (note := tmp_path / 'note').touch()
    os.utime(note, (0, 0))
    monkeypatch.setattr(solution_runtime, '_note_calls', lambda root: str(note))
    meter = solution_runtime._Meter(2)

    def call(*lasts: float) -> None:
        """Each step of the call lasts so long. The first one sends the request."""
        steps = list(lasts)

        def step(wait: float) -> bool:
            nonlocal now
            told.append(note.stat().st_mtime)
            waits.append(wait)
            now += steps.pop(0)
            return not steps

        meter.allow(9, step)

    call(0.001, 0.001)
    call(0.001, 0.001)
    call(0.001, 0.025, 0.05, 0.01)
    goes_on = solution_runtime._GOES_ON
    assert told == pytest.approx([goes_on] * 2 + [100.002] * 4 + [goes_on] * 2)
    assert waits == [0.05] * 2 + [0.025] * 4 + [0.05] * 2
    assert note.stat().st_mtime == pytest.approx(now)
    meter.close()
    assert not note.exists()


@pytest.mark.skipif(sys.platform != 'linux', reason='only Linux tells of them')
def test_the_processes_of_a_verifier_tell_each_other_of_their_calls() -> None:
    verifier = """
import os, time
from concurrent.futures import ProcessPoolExecutor
import deepgym_solution

kept = []

def load(path):
    kept[:] = [deepgym_solution.load_solution(path)]

def ask(seconds):
    kept[0].f(seconds)

def until():
    deepgym_solution._clock.look(at_once=True)
    return [*deepgym_solution._clock.told.asked.values()]

def verify(path, _=None):
    load(path)
    began = time.monotonic()
    with ProcessPoolExecutor(1) as pool:
        pool.submit(load, path).result()
        [mine], [its] = pool.submit(until).result(), until()
        call = pool.submit(ask, 1)
        while until() == [its]:
            pass
        in_it = until()
        call.result()
        [ended] = until()
    notes = [name for name in os.listdir(os.environ['DEEPGYM_NOTES']) if name.startswith('.asked')]
    print(began - mine, its - began, in_it, ended - its, time.monotonic() - ended, until(), notes)
    in_order = 0 <= began - mine < 9 and began < its and its + 1 < ended < time.monotonic()
    return in_order and in_it == [deepgym_solution._GOES_ON] and until() == []
"""
    answer = 'import time\n\ndef f(seconds):\n    time.sleep(seconds)\n'
    result = DeepGym(mode='local').run(Environment(task='t', verifier_code=verifier), answer)
    assert result.passed, result.output
