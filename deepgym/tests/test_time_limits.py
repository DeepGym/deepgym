"""How long a run may last by the clock. Its limits count the time in which the answer could work,
so whoever waits for a run on a busy machine has to wait longer than its ``timeout``: a run that is
cut off has no verdict, where an answer that hangs would get its 0."""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Callable
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from deepgym import DeepGym, Environment
from deepgym.answer_clock import AnswerClock, clocked
from deepgym.api.app import app
from deepgym.async_core import AsyncDeepGym
from deepgym.gym import DeepGymEnv
from deepgym.harbor.export_parts import verifier_folder
from deepgym.integrations.openrlhf import create_openrlhf_router
from deepgym.integrations.trl import make_trl_async_reward_fn, make_trl_reward_fn
from deepgym.integrations.verl import make_verl_compute_score, make_verl_reward_fn
from deepgym.judge import RUNTIME_SOURCE, JudgeJob, longest_run, sandbox_isolation
from deepgym.models import MultiTurnEnvironment
from deepgym.sandbox import LocalExecutor, run_judge_in_sandbox
from deepgym.sandboxes import ExecResult
from tests.single_turn_support import single_turn
from tests.test_sandboxes import FakeSandbox, _async_daytona_box

_BUSY = '''

def _usage(roots, beside):
    """A machine where solutions wait for a CPU nine tenths of the time."""
    now = time.monotonic()
    solutions = {root: _Solution({root: 0.9 * now}, False) for root in roots}
    return _Usage(now, 0.0, now, solutions)


def _solutions(roots):
    return _usage(roots, ()).solutions


_CONFINE_GRACE_S = 1

if __name__ == '__main__' and sys.argv[1:2] == ['--serve']:'''

_ENV = Environment(
    task='t',
    verifier_code=(
        'from deepgym_solution import load_solution\n\n'
        'def verify(solution_path, test_cases_path=None):\n'
        '    return float(load_solution(solution_path).f() == 1)\n'
    ),
    timeout=2,
    case_timeout=2,
)
# By the clock it takes longer than the run's two seconds and the one that the judge gets to finish.
_SLOW = 'import time\n\ndef f():\n    time.sleep(3.5)\n    return 1\n'


def _openrlhf(env: Environment, answer: str) -> float:
    server = FastAPI()
    dg = DeepGym(mode='local')
    server.include_router(create_openrlhf_router(env, dg, infra_failure_score='nan'))
    asked = {'prompts': ['t'], 'outputs': [answer]}
    return TestClient(server).post('/reward/score', json=asked).json()['rewards'][0]


async def _over_http(env: Environment, answer: str) -> float:
    class Client(httpx.AsyncClient):
        async def post(self, url: str, *, timeout: float, **asked: object) -> httpx.Response:
            assert timeout == longest_run(env.timeout) + 30
            return await super().post(url, timeout=timeout, **asked)

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('DEEPGYM_NO_AUTH', 'true')
        patch.setattr(httpx, 'AsyncClient', lambda: Client(transport=httpx.ASGITransport(app=app)))
        return (await AsyncDeepGym(api_url='http://testserver').run(env, answer)).score


def _dg(**options: bool) -> DeepGym:
    return DeepGym(mode='local', **options)


WAYS: dict[str, Callable[[Environment, str], float]] = {
    'run': lambda env, answer: _dg().run(env, answer).score,
    'confined': lambda env, answer: _dg(confine_local_judge=True).run(env, answer).score,
    'run_batch': lambda env, answer: _dg().run_batch(env, [answer] * 2).results[1].score,
    'async': lambda env, answer: asyncio.run(AsyncDeepGym(mode='local').run(env, answer)).score,
    'http': lambda env, answer: asyncio.run(_over_http(env, answer)),
    'gym': lambda env, answer: DeepGymEnv(env, _dg()).step(answer)[1],
    'screen': lambda env, answer: single_turn(_dg(), env, answer)[1].score,
    'trl': lambda env, answer: make_trl_reward_fn(env, _dg())([answer])[0],
    'trl async': lambda env, answer: asyncio.run(make_trl_async_reward_fn(env, _dg())([answer]))[0],
    'verl': lambda env, answer: make_verl_compute_score(env, _dg())('d', answer, None)['score'],
    'verl batch': lambda env, answer: make_verl_reward_fn(env, _dg())({'responses': [answer]})[0],
    'openrlhf': _openrlhf,
}


@pytest.fixture
def busy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Have each local run on a machine like that."""
    serve = "\nif __name__ == '__main__' and sys.argv[1:2] == ['--serve']:"
    assert RUNTIME_SOURCE.count(serve) == 1
    monkeypatch.setattr('deepgym.judge.RUNTIME_SOURCE', RUNTIME_SOURCE.replace(serve, _BUSY))


@pytest.mark.usefixtures('busy')
@pytest.mark.parametrize('way', WAYS.values(), ids=WAYS)
def test_whoever_waits_for_a_run_lets_an_answer_finish_on_a_busy_machine(
    monkeypatch: pytest.MonkeyPatch, way: Callable[[Environment, str], float]
) -> None:
    monkeypatch.setattr('deepgym.judge.DEADLINE_GRACE_S', 1)

    assert way(_ENV, _SLOW) == 1.0


@pytest.mark.usefixtures('busy')
@pytest.mark.parametrize('how', ['fork', 'spawn'])
def test_a_verifier_may_start_a_process_for_each_case_there(how: str) -> None:
    """The last one starts when more seconds have passed than the run has."""
    verifier = f"""
import multiprocessing
from deepgym_solution import load_solution

def ask(path):
    return load_solution(path).f() == 1

def verify(path, test_cases_path=None):
    with multiprocessing.get_context({how!r}).Pool(1, maxtasksperchild=1) as pool:
        return all(pool.map(ask, [path] * 3, chunksize=1))
"""
    result = _dg().run(Environment(task='t', verifier_code=verifier, timeout=6), _SLOW)
    assert result.score == 1.0, result.stderr


def test_an_answer_leaves_openrlhf_time_for_its_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    # A request there has so many seconds in all, so the run may last 90 - 20 of them.
    stretches, run = [], LocalExecutor.run
    monkeypatch.setattr('deepgym.integrations.openrlhf._REQUEST_BUDGET_S', 90.5)
    monkeypatch.setattr(
        LocalExecutor, 'run', lambda self, job: [stretches.append(job.stretch), run(self, job)][1]
    )
    assert _openrlhf(_ENV.model_copy(update={'timeout': 30}), 'def f():\n    return 1\n') == 1.0
    assert stretches == [90 - 20 - 30 - 5]


def test_the_verifier_of_a_local_session_has_its_whole_limit() -> None:
    says = 'import json, os, time\nleft = float(os.environ["DEEPGYM_DEADLINE"]) - time.time()\n'
    says += 'print(json.dumps({"score": 1.0, "passed": True, "details": str(left)}))\n'
    env = MultiTurnEnvironment(task='t', timeout_per_step=3, final_verifier_code=says)
    with DeepGym(mode='local').session(env) as session:
        session.start()
        assert 2.5 < float(session.score().output) <= 3


def test_an_exported_task_goes_by_the_clock() -> None:
    job = JudgeJob.for_environment(_ENV, '')
    files = verifier_folder(job, '/app/solution.py')
    given = files['tests/judge.sh']
    assert 'DEEPGYM_CASE_TIMEOUT=2' in given and 'DEEPGYM_STRETCH' not in given
    assert 'DEEPGYM_NOTES=' in given  # by which the end of a solution spares the others
    assert f'timeout --signal=KILL {_ENV.timeout + 5} ' in files['tests/test.sh']


def test_the_judge_knows_whose_processes_a_sandbox_runs() -> None:
    assert sandbox_isolation('0 999 987 /usr/bin/python3 1 -cap_0')[0]['uid'] == 999


def test_every_provider_gives_the_judge_the_whole_time_of_a_run() -> None:
    # Each runs the judge through one of these two, which says how long that may take.
    asked, passes = [], '{"score": 1.0, "passed": true}'
    users = '0 999 987 /usr/bin/python3 1 -cap_0'

    class Box(FakeSandbox):
        def exec(self, command: str, **options: object) -> ExecResult:
            if 'DEEPGYM_LIMIT' in command:
                asked.append((options['timeout'], options['env']['DEEPGYM_STRETCH']))
            return super().exec(command, **options)

    class Process:
        async def exec(self, command: str, **options: object) -> SimpleNamespace:
            if 'DEEPGYM_LIMIT' in command:
                limit = re.search(r'timeout --kill-after=2 (\d+)', command)[1]
                asked.append((int(limit), options['env']['DEEPGYM_STRETCH']))
            said = users if 'useradd' in command else 'root' if 'id -u' in command else passes
            return SimpleNamespace(exit_code=0, result=said)

    job = JudgeJob.for_environment(_ENV.model_copy(update={'timeout': 30}), _SLOW)
    run_judge_in_sandbox(Box(True, [('useradd', users), ('DEEPGYM_LIMIT', passes)]), job)
    asyncio.run(AsyncDeepGym(mode='local')._run_judge(_async_daytona_box(Process()), job))

    assert asked == [(95, '60')] * 2


@pytest.mark.parametrize(
    ('timeout', 'left', 'stretch'),
    [
        (30, None, 60),
        (30, 1000, 60),
        (30, 100, 45),
        (30, 55, 0),
        (30, 10, 0),
        (200, 150, 0),
        (5, None, 10),
        (1, None, 10),  # a busy machine takes as long to start an answer with a short limit
        (1, 31, 5),
    ],
)
def test_a_run_ends_before_its_caller_wants_the_grade(
    timeout: int, left: float | None, stretch: int
) -> None:
    env = _ENV.model_copy(update={'timeout': timeout})
    clock = AnswerClock() if left is None else AnswerClock(deadline=time.monotonic() + left + 0.5)

    with clocked(clock):
        job = JudgeJob.for_environment(env, _SLOW)

    assert (job.stretch, job.host_timeout) == (stretch, timeout + stretch + 5)
