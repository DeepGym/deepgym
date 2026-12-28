"""Threads that call one module take their turns in the order in which they came."""

from __future__ import annotations

import subprocess
import sys

import pytest

_TURNS = """
import signal, threading, time
from deepgym.solution_runtime import _Turns

class Turns(_Turns):
    line = []  # one place for each that has come so far, after one that is there from the start

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name == '_last':
            self.line.append(value)

    def until_in_line(self, count):
        while len(self.line) <= count:
            time.sleep(0.001)

turns, came, inside, may_leave = Turns(), [], threading.Event(), threading.Event()

def first():
    inside.set()
    may_leave.wait()
    time.sleep(0.05)
    came.append('first')

def as_second_of_three(ring):
    # The main thread waits, with one inside and one behind it. Then its alarm goes off.
    def rings():
        turns.until_in_line(2)
        threading.Thread(target=turns.take, args=(lambda: came.append('third'),)).start()
        turns.until_in_line(3)
        signal.pthread_kill(threading.main_thread().ident, signal.SIGALRM)

    signal.signal(signal.SIGALRM, ring)
    threading.Thread(target=turns.take, args=(first,)).start()
    inside.wait()
    threading.Thread(target=rings).start()
    turns.take(lambda: came.append('second'))

def until_all_have_left():
    for thread in threading.enumerate():
        if thread is not threading.main_thread():
            thread.join()
"""


def _run(script: str) -> None:
    subprocess.run([sys.executable, '-c', _TURNS + script], check=True, timeout=30)


def test_who_has_just_had_a_turn_comes_after_those_who_wait() -> None:
    _run("""
def calls(name):
    for _ in range(20):
        turns.take(lambda: at_work(name))

def at_work(name):
    came.append(name)
    turns.until_in_line(min(len(came) + 2, 60))  # The two others wait when this one leaves.

for name in 'abc':
    threading.Thread(target=calls, args=(name,)).start()
until_all_have_left()
assert came == came[:3] * 20 and len({*came}) == 3, came
""")


@pytest.mark.skipif(sys.platform == 'win32', reason='no such signal there')
def test_one_that_an_alarm_cuts_off_leaves_its_place() -> None:
    """The next one comes in then, but not before the one inside has left."""
    _run("""
def ring(*_):
    raise TimeoutError

try:
    as_second_of_three(ring)
except TimeoutError:
    came.append('cut off')
may_leave.set()
until_all_have_left()
turns.take(lambda: came.append('again'))
assert came == ['cut off', 'first', 'third', 'again'], came
""")


@pytest.mark.skipif(sys.platform == 'win32', reason='no such signal there')
def test_a_signal_handler_waits_only_for_the_one_inside() -> None:
    """Not for its own thread, nor for those behind it."""
    _run("""
def ring(*_):
    may_leave.set()
    turns.take(lambda: came.append('handler'))

as_second_of_three(ring)
until_all_have_left()
assert came == ['first', 'handler', 'second', 'third'], came
""")


def test_a_signal_handler_may_come_between_any_two_steps() -> None:
    """While its thread holds a place in line, that has to be known, or it waits for itself."""
    _run("""
class Here(set):
    def add(self, thread):
        handler(), super().add(thread), handler()

    def discard(self, thread):
        handler(), super().discard(thread), handler()

def handler():
    here, turns._here = turns._here, {*turns._here}  # Nothing comes in between its own steps.
    turns.take(lambda: came.append('handler'))
    turns._here = here

turns._here = Here()
turns.take(lambda: came.append('call'))
assert came == ['handler', 'handler', 'call', 'handler', 'handler'], came
""")
