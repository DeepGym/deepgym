"""A look-up that threads share: the first one asks, and those that start with it wait for its
answer."""

from __future__ import annotations

import threading
from collections.abc import Callable
from functools import cache
from typing import ParamSpec, TypeVar

P = ParamSpec('P')
T = TypeVar('T')


def shared_lookup(look_up: Callable[P, T]) -> Callable[P, T]:
    """*look_up*, whose answers are kept. One that raises is made anew the next time."""
    answers, asking = cache(look_up), threading.Lock()

    def answer(*args: P.args, **kwargs: P.kwargs) -> T:
        with asking:
            return answers(*args, **kwargs)

    return answer
