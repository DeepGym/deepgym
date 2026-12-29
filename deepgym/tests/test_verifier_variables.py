"""What an environment gives its verifier through ``env_vars``: DeepGym starts no program with it.
In a local run the verifier has it from its first line on."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import subprocess
from collections.abc import Callable

import pytest

from deepgym import solution_runtime
from deepgym.judge import JudgeJob, local_judge
from deepgym.models import Environment, VerifierResult
from deepgym.sandbox import AsyncLocalExecutor, ExecutionResult, LocalExecutor

Run = Callable[[JudgeJob], ExecutionResult]

_RUNS: dict[str, Run] = {
    'sync': lambda job: LocalExecutor().run(job),
    'async': lambda job: asyncio.run(AsyncLocalExecutor().run(job)),
    'confined': lambda job: LocalExecutor(confined=True).run(job),
}
in_each_run = pytest.mark.parametrize('run', _RUNS.values(), ids=_RUNS)


def _judged(run: Run, verifier: str, given: dict[str, str]) -> VerifierResult:
    env = Environment(task='t', verifier_code=verifier, env_vars=given)
    return run(JudgeJob.for_environment(env, 'def f():\n    return 1\n')).verifier_result


_GIVEN = {'PASSWORD': 'CANARY \'"\\\n=ü🙂\udcff', 'EMPTY': '', 'HOME': '/nowhere'}
_HAS_THEM = (
    f'{{name: os.environ.get(name) for name in {_GIVEN!r}}} == {_GIVEN!r}'
    ' and not os.listdir(os.environ["TMPDIR"])'
)
_SHAPES = {
    'script': 'from __future__ import annotations\nimport json, os\n'
    f'HAS = {_HAS_THEM}\nif __name__ == "__main__":\n'
    '    print(json.dumps({"score": float(HAS), "passed": HAS}))\n',
    'function': f'import os\nHAS = {_HAS_THEM}\n\ndef verify(solution_path):\n    return HAS\n',
    'body': f'import os\nreturn {_HAS_THEM}\n',
}


@in_each_run
@pytest.mark.parametrize('verifier', _SHAPES.values(), ids=_SHAPES)
def test_a_verifier_has_them_from_its_first_line_on(run: Run, verifier: str) -> None:
    """And nothing in its folder for files of its own."""
    assert _judged(run, verifier, _GIVEN).passed


@pytest.mark.parametrize('kind', ['sync', 'async'])
def test_a_verifier_is_started_without_them(kind: str) -> None:
    """Nor with what DeepGym itself tells it. ``ps`` shows what a program was started with."""
    verifier = """
import os, subprocess
ps = ["ps", "eww", "-o", "command=", "-p", str(os.getpid())]
return {"score": 1.0, "details": subprocess.run(ps, capture_output=True, text=True).stdout}
"""
    shown = _judged(_RUNS[kind], verifier, {'PASSWORD': 'CANARY'}).details or ''

    assert ' PATH=' in shown
    assert 'CANARY' not in shown and ' DEEPGYM_POLICY_DIR=' not in shown


@in_each_run
def test_what_deepgym_starts_for_a_verifier_gets_none_of_them(run: Run) -> None:
    verifier = """
import json, os, subprocess
from deepgym_solution import load_solution

names = []

class Noted(subprocess.Popen):
    def __init__(self, *args, env=None, **more):
        names.append(list(os.environ if env is None else env))
        super().__init__(*args, env=env, **more)

subprocess.Popen = Noted

def verify(solution_path):
    load_solution(solution_path).f()
    return {"score": 1.0, "details": json.dumps(names)}
"""
    started = json.loads(_judged(run, verifier, {'PASSWORD': 'CANARY'}).details or '')

    own = {'PATH', 'DEEPGYM_ISOLATION', 'DEEPGYM_PYTHON', 'DEEPGYM_NOTES', 'DEEPGYM_BEGAN'}
    assert started and all(own.issuperset(names) for names in started)


def test_what_ends_an_answer_in_a_sandbox_gets_none_of_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """There an answer has a user of its own, and DeepGym ends all processes of that user."""
    isolation = {'kind': 'user', 'prefix': ['as-that-user']}
    monkeypatch.setenv('DEEPGYM_ISOLATION', json.dumps(isolation))
    monkeypatch.setenv('PASSWORD', 'CANARY')
    given = []
    monkeypatch.setattr(
        subprocess, 'Popen', lambda command, *, env, **_: contextlib.nullcontext(given.append(env))
    )
    solution_runtime._sweep_solver_user()
    assert given == [{'PATH': os.environ['PATH']}]


@pytest.mark.parametrize('confined', [False, True], ids=['unconfined', 'confined'])
def test_a_verifier_is_started_only_with_those_that_work_from_the_start(confined: bool) -> None:
    """Python, the system's loader and its libraries look at theirs only then."""
    first = {'PATH': '/bin', 'TZ': 'XYZ-3', 'PYTHONPATH': '/a', 'LD_PRELOAD': '', 'DYLD_X': ''}
    first |= {'OBJC_DISABLE_INITIALIZE_FORK_SAFETY': 'YES', 'MALLOC_X': '1', 'GLIBC_TUNABLES': ''}
    later = {'SEED': '7', 'PASSWORD': 'x', 'LD_SDK_KEY': 'x', 'PYTHONANYWHERE_API_TOKEN': 'x'}
    job = JudgeJob(verifier='', solution='', env_vars=first | later)

    with local_judge(job, confined=confined) as (_, env, _):
        assert first.items() <= env.items() and not later.keys() & env.keys()


@in_each_run
def test_those_that_work_from_the_start_do(run: Run) -> None:
    verifier = (
        'import sys, time\nreturn (sys.flags.hash_randomization, time.timezone) == (0, -10800)'
    )
    assert _judged(run, verifier, {'PYTHONHASHSEED': '0', 'TZ': 'XYZ-3'}).passed


def test_what_a_verifier_starts_has_them_too() -> None:
    """A program, and a child that runs the verifier's file again."""
    verifier = """
import json, multiprocessing, os, subprocess

def look(_):
    return os.environ.get("SEED")

if __name__ == "__main__":
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        seen = pool.map(look, [0])
    seen.append(subprocess.run("echo $SEED", shell=True, capture_output=True, text=True).stdout)
    print(json.dumps({"score": 1.0, "passed": True, "details": json.dumps(seen)}))
"""
    assert _judged(_RUNS['sync'], verifier, {'SEED': '7'}).details == '["7", "7\\n"]'


@in_each_run
def test_what_deepgym_tells_the_verifier_counts_for_more(run: Run) -> None:
    names = ['DEEPGYM_CASE_TIMEOUT', 'TMPDIR']
    verifier = f'import os\nreturn "own" not in [os.environ[name] for name in {names}]'
    assert _judged(run, verifier, dict.fromkeys(names, 'own')).passed
