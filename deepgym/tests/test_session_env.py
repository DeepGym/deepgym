"""A function-style coding env run as a shell session (deepgym.session_env), locally."""

from __future__ import annotations

import types
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.benchmark_envs import RepoPatchEnvironment
from deepgym.harbor import HarborEnvironment
from deepgym.models import Action, Environment, MultiTurnEnvironment, RunResult
from deepgym.qa.checks import episode
from deepgym.session_env import SOLUTION_FILE, as_session_env
from tests.test_harbor_task_config import task_folder
from tests.test_integrations_verl_tool import _rollout, verl  # noqa: F401 - the stand-in verl

ANSWER = 'def answer():\n    return 42\n'

SCRIPT_VERIFIER = """\
from __future__ import annotations

import json
import sys

from deepgym_solution import load_solution


def verify(path: str) -> dict:
    ok = load_solution(path).answer() == 42
    return {"score": float(ok), "passed": ok}


if __name__ == "__main__":
    print(json.dumps(verify(sys.argv[1])))
"""

FUNCTION_VERIFIER = """\
from deepgym_solution import load_solution


def verify(solution_path, test_cases_path=None):
    return load_solution(solution_path).answer() == 42
"""

BODY_VERIFIER = """\
from deepgym_solution import load_solution
return load_solution(solution_path).answer() == 42
"""


def _write(content: str) -> list[Action]:
    """Actions that write *content* as the answer file."""
    return [Action(action_type='write_file', path=SOLUTION_FILE, content=content)]


def test_reference_episode_passes(local_dg: DeepGym, sorting_env: Environment) -> None:
    env = as_session_env(sorting_env)

    assert isinstance(env, MultiTurnEnvironment)
    assert env.task.endswith(
        f'Write your answer to `{SOLUTION_FILE}` in your working directory, then send `done`.\n'
    )
    assert env.reference_actions == [
        *_write(sorting_env.reference_solution),
        Action(action_type='done'),
    ]
    result = episode(env, env.reference_actions, local_dg)
    assert (result.score, result.passed) == (1.0, True)


@pytest.mark.parametrize('answer', ['def sort_list(lst):\n    return lst\n', None])
def test_wrong_or_missing_answer_is_a_judged_zero(
    local_dg: DeepGym, sorting_env: Environment, answer: str | None
) -> None:
    actions = [] if answer is None else _write(answer)
    result = episode(as_session_env(sorting_env), actions, local_dg)

    assert result.has_verdict
    assert result.passed is False
    assert result.score < 1.0


@pytest.mark.parametrize('source', [SCRIPT_VERIFIER, FUNCTION_VERIFIER, BODY_VERIFIER])
def test_every_verifier_shape_grades_the_answer_file(local_dg: DeepGym, source: str) -> None:
    env = as_session_env(Environment(task='Return 42 from answer().', verifier_code=source))

    # A program as written, as a folder env's verifier.py is: future imports first.
    compile(env.final_verifier_code, 'verifier.py', 'exec')
    right = episode(env, _write(ANSWER), local_dg)
    wrong = episode(env, _write(ANSWER.replace('42', '41')), local_dg)
    assert (right.passed, right.score) == (True, 1.0)
    assert wrong.has_verdict and wrong.passed is False


@pytest.mark.parametrize(('answer', 'score'), [('42', 1.0), ('41', 0.0)])
def test_a_gym_that_an_older_release_saved_is_graded_as_a_new_one(
    local_dg: DeepGym, answer: str, score: float
) -> None:
    """0.8.28 saved this one. Its verifier leaves a server running that logs in JSON."""
    saved = Path(__file__).parent / 'fixtures/session_gym_0_8_28.json'
    env = MultiTurnEnvironment.model_validate_json(saved.read_text())
    result = episode(env, _write(answer), local_dg)
    assert (result.score, result.error_type) == (score, None)


@pytest.mark.parametrize('first', ['', 'import os; os.environ.clear(); '], ids=['', 'cleared'])
def test_case_timeout_carries_over(local_dg: DeepGym, first: str) -> None:
    """Also if the verifier clears its environment."""
    verifier = SCRIPT_VERIFIER.replace('answer()', 'slow()').replace('ok = ', f'{first}ok = ')
    env = as_session_env(Environment(task='t', verifier_code=verifier, case_timeout=1))
    slow = 'import time\n\n\ndef slow():\n    time.sleep(3)\n    return 42\n'

    result = episode(env, _write(slow), local_dg)
    assert result.passed is False
    assert result.error_type == 'solution_timeout'


def test_case_timeout_holds_in_a_program_of_the_verifier(local_dg: DeepGym) -> None:
    program = 'import sys; from deepgym_solution import load_solution as l; l(sys.argv[1]).slow()'
    verifier = f"""
import os, subprocess, sys
own = {{'PYTHONPATH': os.pathsep.join(sys.path)}}
done = subprocess.run([sys.executable, '-c', {program!r}, solution_path], env=own)
return done.returncode == 0
"""
    env = as_session_env(Environment(task='t', verifier_code=verifier, case_timeout=1))
    slow, quick = (f'import time\n\n\ndef slow():\n    time.sleep({s})\n' for s in (3, 0))

    assert [episode(env, _write(each), local_dg).passed for each in (slow, quick)] == [False, True]


def test_run_settings_carry_over(sorting_env: Environment) -> None:
    update = {'timeout': 7, 'image': 'python:3.12-slim', 'snapshot': 'deps'}
    env = as_session_env(sorting_env.model_copy(update=update))

    assert (env.timeout_per_step, env.image, env.snapshot) == (7, 'python:3.12-slim', 'deps')
    assert (env.difficulty, env.domain, env.tags) == ('easy', 'coding', ['sorting'])


def test_session_and_harbor_envs_pass_through(tmp_path: Path) -> None:
    harbor = HarborEnvironment.from_dir(task_folder(tmp_path, '[environment]\nworkdir="/app"\n'))
    for env in (MultiTurnEnvironment(task='t'), harbor):
        assert as_session_env(env) is env


# Answers the sorting env grades differently: right, wrong, a built-in sort (penalized), a
# crash on every case, no sort_list at all, and code that doesn't compile.
ANSWERS = [
    None,
    'def sort_list(lst):\n    return lst\n',
    'def sort_list(lst):\n    return sorted(lst)\n',
    'def sort_list(lst):\n    raise ValueError(lst)\n',
    'def other(lst):\n    return lst\n',
    'def sort_list(lst:\n',
]
# Scored by the share of cases right, so a partial answer earns a score between 0 and 1.
SHARE_VERIFIER = """\
from deepgym_solution import load_solution


def verify(solution_path, test_cases_path=None):
    double = load_solution(solution_path).double
    right = [double(n) == 2 * n for n in range(4)]
    return {"score": sum(right) / 4, "passed": all(right)}
"""
HALF = 'def double(n):\n    return 2 * n if n < 2 else n\n'


def _graded(result: RunResult) -> tuple:
    """What a grade says, without the run's own details (time, sandbox, output text)."""
    cases = [(case.passed, case.score) for case in result.cases or []]
    fields = (result.score, result.passed, result.error_type, result.reward_components)
    return (*fields, result.metrics, cases, result.has_verdict)


@pytest.mark.parametrize('answer', [*ANSWERS, HALF], ids=range(len(ANSWERS) + 1))
def test_a_session_grades_as_a_single_run_does(
    local_dg: DeepGym, sorting_env: Environment, answer: str | None
) -> None:
    partial = answer == HALF
    env = Environment(task='Double n.', verifier_code=SHARE_VERIFIER) if partial else sorting_env
    answer = answer or sorting_env.reference_solution

    single = local_dg.run(env, answer)
    session = episode(as_session_env(env), _write(answer), local_dg)

    assert _graded(session) == _graded(single)
    assert single.has_verdict and (single.score == 0.5 or not partial)


@pytest.mark.parametrize(
    ('update', 'problem'),
    [
        ({'test_cases': [{'input': 1}]}, 'test cases'),
        ({'env_vars': {'MODE': 'x'}}, 'environment variables'),
        ({'support_files': {'helpers.py': 'X = 1'}}, 'support files'),
        ({'language': 'javascript'}, 'javascript'),
        ({'type': 'tool-use'}, 'tool-use'),
    ],
)
def test_refuses_settings_a_session_cannot_carry(
    sorting_env: Environment, update: dict, problem: str
) -> None:
    with pytest.raises(ValueError, match=problem):
        as_session_env(sorting_env.model_copy(update=update))


def test_refuses_a_repo_patch_env() -> None:
    env = RepoPatchEnvironment(task='t', repo_dir='/repo', test_command='pytest')
    with pytest.raises(ValueError, match='patch to a repository'):
        as_session_env(env)


def test_verl_tool_runs_a_function_env(
    verl: types.ModuleType,  # noqa: F811 - the fixture imported above
    monkeypatch: pytest.MonkeyPatch,
    sorting_env: Environment,
) -> None:
    monkeypatch.setattr(verl, 'load_environment', lambda name, variant=0: sorting_env)
    calls = [
        {'action_type': 'bash', 'content': 'ls'},
        {
            'action_type': 'write_file',
            'path': SOLUTION_FILE,
            'content': sorting_env.reference_solution,
        },
        {'action_type': 'done'},
    ]

    _, output, _ = _rollout(verl, calls)
    assert output.reward_score == 1.0
