"""Verifiers that run the answer and print their verdict in their own way."""

import asyncio

from deepgym import AsyncDeepGym, DeepGym
from deepgym.models import Action, Environment, RunResult
from deepgym.session_env import SOLUTION_FILE, as_session_env

PASSED = '{"score": 1.0, "passed": true}'
CASE = '{"case": 1, "score": 0.0, "passed": false}'
NOTE = 'DeepGym did not see the verifier itself print a verdict.'
STARTS = 'subprocess.run([sys.executable, PATH])'
SAY = 'print(json.dumps({"score": float(right), "passed": right}))'
_HEAD = (
    'from __future__ import annotations\n'
    'import importlib, io, json, multiprocessing, os, runpy, shutil, signal, subprocess, sys\n'
    'import tempfile, time\n'
)


def graded(dg: DeepGym, way: str, env: Environment, answer: str) -> RunResult:
    """What *answer* gets in a 'run', an 'async' one or a 'session'."""
    if way == 'run':
        return dg.run(env, answer)
    if way == 'async':
        return asyncio.run(AsyncDeepGym(mode='local').run(env, answer))
    with dg.session(as_session_env(env)) as session:
        session.start()
        session.step(Action(action_type='write_file', path=SOLUTION_FILE, content=answer))
        return session.score()


def is_judged(dg: DeepGym, code: str, answer: str, *, noted: bool = True, **files: str) -> None:
    """Check that a right *answer* gets a 1, and a wrong one, which subtracts, a 0. *noted* is
    whether stderr says that nobody saw the verifier print it."""
    env = Environment(task='t', verifier_code=code, support_files=files)
    results = [dg.run(env, text) for text in (answer, answer.replace('a + b', 'a - b'))]
    assert [result.score for result in results] == [1.0, 0.0]
    assert [NOTE in result.stderr for result in results] == [noted, noted]


def verifier(kind: str, *lines: str) -> str:
    """A verifier of this *kind* that runs *lines*, in which PATH is the answer's file."""
    start = {
        'script': "if __name__ == '__main__':\n    PATH = sys.argv[1]\n",
        'verify_function': 'def verify(PATH, test_cases_path=None):\n',
        'body': 'if True:\n    PATH = solution_path\n',
    }[kind]
    return _HEAD + start + ''.join(f'    {line}\n' for line in lines)
