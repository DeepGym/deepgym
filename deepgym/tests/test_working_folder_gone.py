"""A verifier whose working folder was removed can start programs as in plain Python, and an answer
among them counts as one that has run. So does one that it loads or starts with deepgym_solution."""

from __future__ import annotations

import os
from unittest.mock import Mock

import pytest

from deepgym import Action, DeepGym, MultiTurnEnvironment, solution_runtime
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


_ASKED = {
    'load_solution': 'ran.load_solution(path).f(3)',
    'load_files': 'ran.load_files({"core.py": open(path).read()}, "core.py").f(3)',
    'run_solution': 'int(ran.run_solution(path).stdout)',
    'run_solution in a folder': 'int(ran.run_solution(path, cwd=tempfile.mkdtemp()).stdout)',
}
_ANSWER = 'def f(n):\n    return {}\n\nif __name__ == "__main__":\n    print(f(3))\n'
_asked_in_each_way = pytest.mark.parametrize('asked', _ASKED.values(), ids=_ASKED)
_right_and_wrong = pytest.mark.parametrize(
    ('gives', 'score'), [('n * n', 1.0), ('n', 0.0)], ids=['right', 'wrong']
)


def _asks(asked: str) -> str:
    return _VERIFIER.format(
        system='pass', runs=f'import deepgym_solution as ran; return {asked} == 9'
    )


@_asked_in_each_way
@_right_and_wrong
def test_an_answer_gets_its_score_there(
    local_dg: DeepGym, asked: str, gives: str, score: float
) -> None:
    env = Environment(task='t', verifier_code=_asks(asked))
    result = local_dg.run(env, _ANSWER.format(gives))
    assert (result.has_verdict, result.score) == (True, score)


@_asked_in_each_way
@_right_and_wrong
def test_and_in_a_session(local_dg: DeepGym, asked: str, gives: str, score: float) -> None:
    says = 'print(\'{"score": %d, "passed": true}\' % verify(os.path.abspath("answer.py")))'
    env = MultiTurnEnvironment(task='t', final_verifier_code=f'{_asks(asked)}\n{says}')
    with local_dg.session(env) as session:
        session.start()
        answer = _ANSWER.format(gives)
        session.step(Action(action_type='write_file', path='answer.py', content=answer))
        session.step(Action(action_type='done'))
        result = session.score()
    assert (result.has_verdict, result.score) == (True, score)


@pytest.mark.parametrize(
    'asked', ['load_solution("solution.py").f(3)', 'run_solution("solution.py")']
)
def test_a_path_that_starts_there_is_the_verifiers_own_fault(local_dg: DeepGym, asked: str) -> None:
    result = local_dg.run(_env('pass', f'import deepgym_solution as ran; ran.{asked}'), 'print(42)')
    assert not result.has_verdict


@pytest.mark.parametrize('error', [FileNotFoundError, PermissionError], ids=['gone', 'closed'])
def test_it_is_not_the_folder_of_a_session(
    monkeypatch: pytest.MonkeyPatch, error: type[OSError]
) -> None:
    monkeypatch.setattr(solution_runtime, '_TOLD', {'DEEPGYM_POLICY_DIR': '/tmp/deepgym:/home'})
    monkeypatch.setattr(os, 'getcwd', Mock(side_effect=error))
    assert solution_runtime._session_workspace() is None
