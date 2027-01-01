"""A look-up that threads share is made once for each question, unless it failed."""

import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from deepgym.shared_lookup import shared_lookup


def test_threads_that_ask_together_share_one_answer() -> None:
    asked = []

    def look_up(name: str) -> str:
        asked.append(name)
        time.sleep(0.05)
        return name.upper()

    found = shared_lookup(look_up)
    with ThreadPoolExecutor(8) as pool:
        answers = list(pool.map(found, 'aabbaabb'))

    assert answers == list('AABBAABB')
    assert sorted(asked) == ['a', 'b']


def test_one_that_failed_is_made_again() -> None:
    answers = iter([OSError('down'), 'an answer'])

    def look_up() -> str:
        answer = next(answers)
        if isinstance(answer, OSError):
            raise answer
        return answer

    found = shared_lookup(look_up)

    with pytest.raises(OSError, match='down'):
        found()
    assert (found(), found()) == ('an answer', 'an answer')
