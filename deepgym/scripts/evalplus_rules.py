"""How a verifier of HumanEval+ or MBPP+ tells whether an output passes.

Nearly always the output has to equal the reference's. For the problems in :data:`RULES` EvalPlus
compares in another way (evalplus/eval/_special_oracle.py, Apache-2.0), and so do the verifiers.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    """What a verifier says of an output."""

    passes: str
    """An expression over the test's `inp`, the `result` and the `expected` output."""
    helper: str = ''
    """The source of the function that the expression calls, if any."""


EQUAL = Rule(
    '_compare(result, expected, ATOL)',
    '''

def _compare(result, expected, atol):
    """Compare result to expected, handling floats with tolerance."""
    if isinstance(expected, float):
        return isinstance(result, (int, float)) and math.isclose(
            result, expected, abs_tol=atol if atol else 1e-6
        )
    if isinstance(expected, list) and isinstance(result, list):
        if len(result) != len(expected):
            return False
        return all(_compare(r, e, atol) for r, e in zip(result, expected))
    if isinstance(expected, tuple) and isinstance(result, tuple):
        if len(result) != len(expected):
            return False
        return all(_compare(r, e, atol) for r, e in zip(result, expected))
    return result == expected
''',
)

# The task asks which elements there are. Their order is that of a set, or up to the solution.
SAME_ELEMENTS = Rule('set(result) == set(expected)')

# The reference returns a match, which can't leave its process. Whether there is one is what counts.
# An output says so by being true, as in the tasks' own tests: `assert not text_match_three("ac")`.
# For EvalPlus each one says so but None and False.
FOUND = Rule('bool(result) == expected')

# The task doesn't say which digits of two numbers of unequal length belong together. The reference
# starts with the first ones. Starting with the last ones is as good.
DIGITS = Rule(
    'result == expected or result == _from_the_last_digit(*inp)',
    '''

def _from_the_last_digit(first, second):
    """The sum of the differences if zeros fill up the shorter number."""
    first, second = str(first), str(second)
    length = max(len(first), len(second))
    pairs = zip(first.zfill(length), second.zfill(length))
    return sum(abs(int(one) - int(other)) for one, other in pairs)
''',
)

# The reference takes the height for that of a side. It can be that of the whole pyramid too.
SURFACE = Rule(
    'result == expected or abs(result - _with_an_upright_height(*inp)) <= ATOL',
    '''

def _with_an_upright_height(edge, height):
    """The surface of the pyramid if *height* goes from the middle of its base to the top."""
    side = math.sqrt((edge / 2) ** 2 + height ** 2)
    return round(edge ** 2 + 2 * edge * side)
''',
)

# A polynomial can have several zeros, and the task asks for any of them. EvalPlus wants a value
# of about 0, which a steep one has at no float. There it is the change of sign that shows a zero.
ZERO = Rule(
    '_compare(result, expected, ATOL) or _is_at_a_zero(result, *inp)',
    EQUAL.helper
    + '''

def _is_at_a_zero(x, coefficients):
    """Whether the polynomial is 0 at *x*, or changes its sign within ATOL of it."""
    def value(x):
        return sum(each * math.pow(x, power) for power, each in enumerate(coefficients))

    return abs(value(x)) <= ATOL or value(x - ATOL) * value(x + ATOL) <= 0
''',
)

RULES = {
    'HumanEval/32': ZERO,
    'Mbpp/2': SAME_ELEMENTS,
    'Mbpp/7': SAME_ELEMENTS,
    'Mbpp/111': SAME_ELEMENTS,
    'Mbpp/140': SAME_ELEMENTS,
    'Mbpp/232': SAME_ELEMENTS,
    'Mbpp/558': DIGITS,
    'Mbpp/579': SAME_ELEMENTS,
    'Mbpp/581': SURFACE,
    'Mbpp/737': FOUND,
    'Mbpp/769': SAME_ELEMENTS,
    'Mbpp/787': FOUND,
    'Mbpp/794': FOUND,
}
"""The rule of each problem that has one of its own, by EvalPlus's id."""
