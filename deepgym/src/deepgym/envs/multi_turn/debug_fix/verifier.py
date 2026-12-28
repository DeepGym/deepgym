"""Final verifier for debug_fix: call the agent's sum_evens once the episode ends.

It runs in the agent's work directory. The agent's buggy.py runs through ``load_solution``,
in its own isolated process, so it can't patch this verifier or hand back an object that
equals everything.

All or nothing: the file as it starts passes some of the cases already, and paying for those
would pay an agent that does nothing.
"""

import json

from deepgym_solution import LaunchError, load_solution

ENTRY = 'buggy.py'

TESTS = [
    ([], 0),
    ([2, 4, 6], 12),
    ([1, 3, 5], 0),
    ([1, 2, 3, 4, 5, 6], 12),
    ([-2, -3, -4], -6),
    # Not in test_buggy.py, which the agent sees.
    ([0, 7, 100], 100),
    ([10, -3, 7, 4, 4], 18),
    ([8], 8),
]


def run_case(index, numbers, expected, function):
    """Call the agent's code on one list and report the outcome with a reason."""
    case = {'id': f'case_{index}', 'input_summary': repr(numbers)}
    case['expected_summary'] = repr(expected)
    try:
        got = function(numbers)
    except LaunchError:
        raise  # the machine couldn't start it: a verifier error, never the agent's 0
    except Exception as exc:
        return {**case, 'passed': False, 'error': f'raised {type(exc).__name__}: {exc}'[:300]}
    case['actual_summary'] = repr(got)[:200]
    if type(got) in (int, float) and got == expected:  # False would equal 0
        return {**case, 'passed': True}
    return {**case, 'passed': False, 'error': f'expected {expected}, got {got!r}'[:300]}


def verify():
    """Score the agent's ENTRY file on every list."""
    try:
        function = load_solution(ENTRY).sum_evens
    except LaunchError:
        raise
    except Exception as exc:
        return [], f'{ENTRY} failed to load: {type(exc).__name__}: {exc}'
    cases = [run_case(i, *test, function) for i, test in enumerate(TESTS)]
    return cases, f'{sum(case["passed"] for case in cases)}/{len(TESTS)} cases passed'


if __name__ == '__main__':
    cases, details = verify()
    passed = bool(cases) and all(case['passed'] for case in cases)
    outcome = {'score': float(passed), 'passed': passed, 'cases': cases, 'details': details}
    print(json.dumps({'schema_version': '1.0', **outcome}))
