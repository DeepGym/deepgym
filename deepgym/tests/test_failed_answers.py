"""A failed answer fails, whichever way the verifier goes through its cases."""

import pytest

from deepgym import DeepGym
from deepgym.models import Environment

_ANSWER = """
import builtins

def double(error, number):
    if error and number == 3:
        raise getattr(builtins, error)('x')
    return 2 * number
"""

_VERIFIER = """
import asyncio, builtins, functools, itertools
from multiprocessing.pool import ThreadPool
from deepgym_solution import load_solution

ERRORS = [
    name for name, kind in vars(builtins).items()
    if isinstance(kind, type) and issubclass(kind, Exception)
]

class Each:
    def __init__(self, get):
        self.get = get

    def __aiter__(self):
        return self

    async def __anext__(self):
        if (got := self.get()) is None:
            raise StopAsyncIteration
        return got

async def awaited(get):
    return [got async for got in Each(get)]

def verify(solution_path, test_cases_path=None):
    solution = load_solution(solution_path)
    numbers, doubles = [1, 2, 3], [2, 4, 6]
    cases = list(zip(numbers, doubles))
    passed = []
    for error in ['', *ERRORS]:
        double = functools.partial(solution.double, error)
        right = lambda case: double(case[0]) == case[1]
        wrong = lambda case: not right(case)
        equal = lambda number, want: right((number, want))
        rest = iter(cases)
        next_right = lambda: (case := next(rest, None)) and right(case)
        try:
            if PASSES:
                passed.append(error)
        except Exception:
            pass
    alone = passed == ['']
    return {'score': float(alone), 'passed': alone, 'details': f'passed with: {passed}'}
"""


@pytest.mark.parametrize(
    'passes',
    [
        'all(map(right, cases))',
        'not list(filter(wrong, cases))',
        'all(got == want for got, want in zip(map(double, numbers), doubles))',
        'all(itertools.starmap(equal, cases))',
        'not list(itertools.filterfalse(right, cases))',
        'all(iter(next_right, None))',
        'all(asyncio.run(awaited(next_right)))',
        'all(ThreadPool(2).map(right, cases))',
    ],
)
def test_an_answer_that_fails_a_case_passes_in_no_loop(passes: str) -> None:
    """Whatever error it raises there; only the answer that raises none passes."""
    env = Environment(task='t', verifier_code=_VERIFIER.replace('PASSES', passes))
    result = DeepGym(mode='local').run(env, _ANSWER)
    assert result.passed, result.output
