"""Whether the time to read a text grows with its length, or with the square of it. A limit in
seconds would ask how fast the machine is as well, and how busy."""

from __future__ import annotations

import time
import timeit
from collections.abc import Callable
from typing import TypeVar

_T = TypeVar('_T')
_R = TypeVar('_R')
_SHORTEST_S = 0.002
"""What takes less time than this says little about its length."""


def assert_linear_time(read: Callable[[_T], _R], short: _T, long: _T) -> _R:
    """Fail if *read* takes more than 48 times as long for *long* as for *short*, which is a 16th of
    its length. That is three times what it takes if the time grows with the length. With the square
    of the length it would be 256 times. Return what *read* gives for *long*.

    In CPU seconds and with the garbage collector off, as timeit has it. The quickest of ten runs
    with *long* counts, so that a busy machine does not decide it: beside other programs one can
    take three times as long. If the first one is quick enough, there is no other.
    """
    given: list[_R] = []

    def seconds(text: _T) -> float:
        return timeit.timeit(lambda: given.append(read(text)), timer=time.process_time, number=1)

    first = max(_SHORTEST_S, min(seconds(short) for _ in range(3)))
    said = f'{first:.3f} s, and ten times more than 48 times that for 16 times the length'
    assert any(seconds(long) < 48 * first for _ in range(10)), said
    return given[-1]
