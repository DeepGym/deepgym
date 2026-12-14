"""A block the grader's Python rejects, for its syntax, a null byte or a lone surrogate,
counts only its `def`, `async def` and `class` lines at column 0 whose next line that is not
blank is indented. Every supported Python rejects a null byte or a lone surrogate before it
parses anything. A block that only a newer Python parses (a 3.12 f-string, or 3.14's
`except A, B:`) is read the same way on an older one for names defined by such a line outside
a string; an alias, or a one-line `def` with no indented line after it, counts only where the
block parses, a `def` line in a string only where it does not, and input too deep for the
grader's Python to parse defines nothing. CI runs this on Python 3.10, 3.11 and 3.12."""

import time

import pytest

from deepgym import DeepGym
from deepgym.integrations.reward import RewardFunction
from deepgym.integrations.verl import extract_code
from tests.test_extract_code import LCS, METHOD, NAIVE, SOLUTION, fenced

# Python 3.12 syntax that 3.10 and 3.11 can't parse (PEP 701, PEP 695).
PEP701 = f'{SOLUTION}\n' + 'LABEL = f"{"lcs"}"\n'
PEP695 = str(SOLUTION).replace('subsequence(', 'subsequence[T: str](', 1)
# A null byte is a ValueError on 3.10 and a SyntaxError on 3.11 and later; a lone surrogate
# is a UnicodeEncodeError, a ValueError, on each.
NULL_BYTE = f'{SOLUTION}# \x00\n'
SURROGATE = f'{SOLUTION}# \ud800\n'
# Syntax errors on every Python, and nesting too deep to parse (a MemoryError on each).
BROKEN = 'def longest_common_subsequence(text1, text2):\n    return (\n'
BROKEN_ASYNC = 'async def longest_common_subsequence[T](text1, text2):\n    return (\n'
BLANK_BEFORE_BODY = 'def longest_common_subsequence(text1, text2):\n\n    return (\n'
# A method is not at column 0, so it does not count. The docstring keeps it off the line right
# after `class Solution:`: the class line's match ends on the first character of the next line,
# so a `def` there would be passed over even if indented lines counted.
BROKEN_METHOD = METHOD.replace('return 0', 'return (').replace(
    'class Solution:\n', 'class Solution:\n    """LeetCode 1143."""\n\n', 1
)
DEEP = 'def longest_common_subsequence(text1, text2):\n    return ' + '-' * 10_000 + '1\n'


@pytest.mark.parametrize(
    ('text', 'graded'),
    [
        (fenced(NAIVE, PEP701), PEP701),
        (fenced(NAIVE, PEP695), PEP695),
        (fenced(NAIVE, NULL_BYTE), NULL_BYTE),
        (fenced(NAIVE, SURROGATE), SURROGATE),
        (fenced(SOLUTION, BROKEN), BROKEN),
        (fenced(SOLUTION, BROKEN_ASYNC), BROKEN_ASYNC),
        (fenced(SOLUTION, BLANK_BEFORE_BODY), BLANK_BEFORE_BODY),
        (fenced(SOLUTION, BROKEN_METHOD), SOLUTION),
        (fenced(SOLUTION, DEEP), SOLUTION),
    ],
    ids=[
        'pep-701-f-string',
        'pep-695-generic',
        'null-byte',
        'lone-surrogate',
        'no-python-parses-it',
        'async-generic-def',
        'blank-line-before-the-body',
        'method-of-a-broken-class-is-not-top-level',
        'too-deep-to-parse-defines-nothing',
    ],
)
def test_a_definition_counts_whatever_python_grades(text: str, graded: str) -> None:
    assert extract_code(text, LCS) == graded


def test_a_broken_final_answer_is_graded_and_scores_0() -> None:
    """Its `def` line has a body, so it is the answer that runs, not the draft before it."""
    assert RewardFunction(LCS, DeepGym(mode='local'))([fenced(SOLUTION, BROKEN)]) == [0.0]


def test_a_long_class_line_that_does_not_parse_is_read_quickly() -> None:
    """The fallback reads a 256,000-character name after `class` in time linear in its length."""
    block = 'class ' + 'a' * 256_000 + '\n'
    start = time.perf_counter()

    assert extract_code(fenced(SOLUTION, block), LCS) == SOLUTION
    assert time.perf_counter() - start < 2
