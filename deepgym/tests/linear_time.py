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

    In CPU seconds and with the garbage collector off, as timeit has it. One of ten tries has to be
    quick enough, so that a busy machine does not decide it: beside other programs a run can take
    three times as long. Each try times *short* again, as the machine can have got slower since.
    """
    given: list[_R] = []

    def seconds(text: _T) -> float:
        return timeit.timeit(lambda: given.append(read(text)), timer=time.process_time, number=1)

    def grows_with_the_length() -> bool:
        first = max(_SHORTEST_S, min(seconds(short) for _ in range(3)))
        return seconds(long) < 48 * first

    said = 'ten times more than 48 times as long for 16 times the length'
    assert any(grows_with_the_length() for _ in range(10)), said
    return given[-1]
