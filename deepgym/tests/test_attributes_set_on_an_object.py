"""An attribute that a verifier sets on an object of the answer stays with the verifier. Its stderr
says that the answer's own object does not get it."""

from __future__ import annotations

import pytest

from deepgym import DeepGym, Environment

_LABELS = """
from deepgym_solution import load_solution

def verify(path, test_cases_path=None):
    solution = load_solution(path)
    stacks = [solution.Stack(), solution.Stack(), solution.Stack()]
    for number, stack in enumerate(stacks):
        stack.label = number
        for item in range(number + 3):
            stack.push(item)
    return all(stack.size() == stack.label + 3 for stack in stacks)
"""
_LINKS = """
from deepgym_solution import load_solution

def verify(path, test_cases_path=None):
    solution = load_solution(path)
    first, second = solution.Node(1), solution.Node(2)
    first.next, second._previous = second, first
    return solution.values(first)[0] == 1 and solution.values(second) == [2]
"""
_STACK = """
class Stack:
    def __init__(self):
        self.items = []

    def push(self, item):
        self.items.append(item)

    def size(self):
        return len(self.items)
"""
_NODE = """
class Node:
    def __init__(self, value):
        self.value, self.next = value, None

def values(node):
    found = []
    while node:
        found.append(node.value)
        node = node.next
    return found
"""
_SAID = "Attribute {!r} was set in the verifier only: the solution's own object does not get it."


@pytest.fixture(scope='module')
def dg() -> DeepGym:
    return DeepGym(mode='local')


@pytest.mark.parametrize(
    ('verifier', 'right', 'wrong', 'names'),
    [
        (_LABELS, _STACK, _STACK.replace('len(self.items)', '0'), ['label']),
        (_LINKS, _NODE, _NODE.replace('return found', 'return [*found, 0]'), ['next', '_previous']),
    ],
    ids=['a label of its own', 'a link'],
)
def test_it_decides_nothing_and_is_said_once_for_each_name(
    dg: DeepGym, verifier: str, right: str, wrong: str, names: list[str]
) -> None:
    env = Environment(task='t', verifier_code=verifier)

    for answer, score in ((right, 1.0), (wrong, 0.0)):
        result = dg.run(env, answer)

        assert (result.score, result.error_type) == (score, None), result.output
        assert result.stderr.splitlines() == [_SAID.format(name) for name in names]


_READS_ITS_STDERR = """
import os, sys, tempfile, warnings
log = tempfile.TemporaryFile()
{before}
from deepgym_solution import load_solution
{after}

def verify(path, test_cases_path=None):
    stack = load_solution(path).Stack()
    stack.label = 0
    log.seek(0)
    return stack.size() == stack.label and log.read() == b''
"""


@pytest.mark.parametrize('when', ['before', 'after'])
@pytest.mark.parametrize(
    'change',
    [
        "warnings.simplefilter('error')",
        'os.close(2)',
        'sys.stderr.close()',
        'sys.stderr = None',
        'os.dup2(log.fileno(), 2)',
        'os.close(2); os.dup(log.fileno())',
        "sys.stderr = open(log.fileno(), 'w', closefd=False)",
    ],
)
def test_what_a_verifier_does_with_its_stderr_changes_no_verdict(
    dg: DeepGym, change: str, when: str
) -> None:
    """The line goes nowhere but to the host: what this verifier reads back stays empty."""
    code = _READS_ITS_STDERR.format(**{'before': '', 'after': '', when: change})

    result = dg.run(Environment(task='t', verifier_code=code), _STACK)

    assert result.score == 1.0, (result.output, result.stderr)


_IN_A_PROGRAM = """
import subprocess, sys

PROGRAM = '''
import sys
from deepgym_solution import load_solution
stack = load_solution(sys.argv[1]).Stack()
stack.label = 0
print(stack.size())
'''

def verify(path, test_cases_path=None):
    done = subprocess.run([sys.executable, '-c', PROGRAM, path], capture_output=True, text=True)
    return done.stdout.strip() == '0' and done.stderr == ''
"""


def test_a_program_of_the_verifiers_that_must_print_no_error_prints_none(dg: DeepGym) -> None:
    result = dg.run(Environment(task='t', verifier_code=_IN_A_PROGRAM), _STACK)

    assert result.score == 1.0, (result.output, result.stderr)
