"""A verifier whose working folder was removed can start programs as in plain Python, and an answer
among them counts as one that has run."""

from __future__ import annotations

import pytest

from deepgym import DeepGym
from deepgym.exceptions import VerifierError
from deepgym.models import Environment
from tests.test_told_for_a_fork import _ON_A_MAC

_VERIFIER = """
import os, pty, subprocess, sys, tempfile
from unittest import mock

def verify(path):
    {system}
    with tempfile.TemporaryDirectory() as place:
        os.chdir(place)
    {runs}
    return '42' in open(path).read()
"""
_TOOL = '(["/bin/echo", "ready"])'
_on_each_system = pytest.mark.parametrize('system', ['pass', _ON_A_MAC], ids=['here', 'on a Mac'])
_by_each_start = pytest.mark.parametrize('starts', ['pty.spawn', 'subprocess.run'])


def _env(system: str, runs: str) -> Environment:
    return Environment(task='t', verifier_code=_VERIFIER.format(system=system, runs=runs))


@_on_each_system
@_by_each_start
@pytest.mark.parametrize(('answer', 'score'), [('print(42)', 1.0), ('print(41)', 0.0)])
def test_it_goes_on_after_a_tool_of_its_own(
    local_dg: DeepGym, system: str, starts: str, answer: str, score: float
) -> None:
    result = local_dg.run(_env(system, starts + _TOOL), answer)
    assert (result.has_verdict, result.score) == (True, score)


@_on_each_system
@_by_each_start
def test_an_answer_that_it_refuses_by_its_exit_code_gets_a_0(
    local_dg: DeepGym, system: str, starts: str
) -> None:
    runs = f'{starts}([sys.executable, path]); sys.exit(1)'
    result = local_dg.run(_env(system, runs), 'print(41)')
    assert (result.score, result.error_type) == (0.0, 'solution_error')


@_on_each_system
@_by_each_start
def test_a_tool_of_its_own_is_no_answer(local_dg: DeepGym, system: str, starts: str) -> None:
    with pytest.raises(VerifierError, match='did not produce valid JSON'):
        local_dg.run(_env(system, f'{starts}{_TOOL}; sys.exit(1)'), 'print(41)')
