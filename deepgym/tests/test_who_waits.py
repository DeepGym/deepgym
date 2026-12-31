"""Forty rollouts at once on an E2B account that is full with ten sandboxes."""

from __future__ import annotations

import ast
import asyncio
import re
import threading
import types
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from pathlib import Path

import pytest

import deepgym
from deepgym import DeepGym
from deepgym.agents.base import AgentResult
from deepgym.exceptions import SandboxUnreachableError
from deepgym.models import Action, Environment, MultiTurnEnvironment, Observation
from deepgym.sandboxes import places
from deepgym.session import Session
from tests.e2b_account import Account, e2b_account, until  # noqa: F401
from tests.test_integrations_verl_tool import WRITE_AND_FINISH, verl  # noqa: F401

RUN = Environment(task='t', verifier_code='return 1.0')
EPISODE = MultiTurnEnvironment(task='t', final_verifier_code='return 1.0')
LOOK, DONE = Action(action_type='bash', content='ls'), Action(action_type='done')

OF_OUR_RUNS = 40
"""How many of forty get a score if DeepGym opens and deletes the sandbox itself."""


def agent_object(acts: Callable[[Observation], Action]) -> types.SimpleNamespace:
    """One that plays as the function *acts* does."""

    def run(session: Session, seen: Observation, **_: object) -> AgentResult:
        while not seen.done:
            seen = session.step(acts(seen))
        return AgentResult(trajectory=session.trajectory, termination_reason='completed')

    return types.SimpleNamespace(run=run)


def how_many(rollout: Callable[[int], Awaitable[bool]]) -> int:
    async def all_of_them() -> int:
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(14))
        plays = [rollout(n) for n in range(40)]
        return (await asyncio.gather(*plays, return_exceptions=True)).count(True)

    return asyncio.run(all_of_them())


def test_a_batch(account: Account) -> None:
    account.first_refuses = 40 - OF_OUR_RUNS or 1

    batch = DeepGym(mode='e2b').run_batch(RUN, ['x = 1'] * 40, max_parallel=40)

    assert batch.passed == OF_OUR_RUNS and account.refused and not account.running


def test_episodes_of_mixed_length(account: Account) -> None:
    account.first_refuses, dg = 40 - OF_OUR_RUNS or 1, DeepGym(mode='e2b')

    async def rollout(n: int) -> bool:
        steps = iter([*[LOOK] * (n % 4), DONE])
        agent = (lambda _: next(steps)) if n % 2 else agent_object(lambda _: next(steps))
        return (await asyncio.to_thread(dg.run_episode, EPISODE, agent))[1].passed

    assert how_many(rollout) == OF_OUR_RUNS and account.refused and not account.running


def test_episodes_whose_agents_score_their_answer(account: Account) -> None:
    """What an agent runs does not wait, but it ends by itself. So the episodes can count on it."""
    account.first_refuses, dg = 50 - OF_OUR_RUNS, DeepGym(mode='e2b')  # ten of them runs of agents

    def acts(_: Observation) -> Action:
        until(lambda: account.running == 10 or account.refused)
        with suppress(SandboxUnreachableError):
            dg.run(RUN, 'x = 1')
        return DONE

    async def rollout(_: int) -> bool:
        return (await asyncio.to_thread(dg.run_episode, EPISODE, acts))[1].passed

    assert how_many(rollout) == OF_OUR_RUNS and account.refused and not account.running


def test_runs_beside_episodes(account: Account) -> None:
    """Those get their places, but take none from the runs."""
    account.first_refuses, dg = 40 - OF_OUR_RUNS or 1, DeepGym(mode='e2b')

    async def rollout(n: int) -> bool:
        if n % 2:
            return (await asyncio.to_thread(dg.run, RUN, 'x = 1')).passed
        return (await asyncio.to_thread(dg.run_episode, EPISODE, lambda _: DONE))[1].passed

    assert how_many(rollout) == OF_OUR_RUNS and account.refused and not account.running


def test_rollouts_of_verl(verl: types.ModuleType, account: Account) -> None:  # noqa: F811
    account.first_refuses = 40 - OF_OUR_RUNS or 1
    tool = verl.DeepGymSessionTool({'environment': 'x', 'mode': 'e2b'}, None)

    async def rollout(_: int) -> bool:
        return (await verl.DeepGymAgentLoop([tool], WRITE_AND_FINISH).run({})).reward_score == 1.0

    assert how_many(rollout) == OF_OUR_RUNS and account.refused and not account.running


@pytest.mark.parametrize(
    ('openers', 'players', 'each', 'get_a_score'),
    [
        (1, 10, 1, 10),  # One thread opens all of them, and others play.
        (4, 14, 1, 10),
        (2, None, 1, 10),  # The same threads open and play, as with asyncio.to_thread.
        (4, None, 1, 10),
        (14, None, 1, 10),
        (1, 14, 2, 5),  # Each rollout needs two sessions, or three.
        (1, 14, 3, 3),
    ],
)
def test_sessions_that_the_callers_own_code_opens(
    account: Account, openers: int, players: int | None, each: int, get_a_score: int
) -> None:
    account.first_refuses, dg = 40 - get_a_score, DeepGym(mode='e2b')
    opens = ThreadPoolExecutor(openers)
    plays = ThreadPoolExecutor(players) if players else opens

    async def rollout(_: int) -> bool:
        call, passed = asyncio.get_running_loop().run_in_executor, []
        with ExitStack() as mine:
            for session in await call(
                opens, lambda: [mine.enter_context(dg.session(EPISODE)) for _ in range(each)]
            ):
                await call(plays, session.start)
                await call(plays, session.step, DONE)
                passed.append((await call(plays, session.score)).passed)
        return all(passed)

    assert how_many(rollout) == get_a_score and account.refused and not account.running


def test_nothing_waits_for_long_that_an_agents_code_runs(
    account: Account, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ten episodes have all places. Each would wait until another one ends. Nobody can see that an
    agent started a thread."""
    monkeypatch.setattr(places, '_BESIDE_S', 0.1)
    all_ten, dg = threading.Barrier(10), DeepGym(mode='e2b')

    def acts(seen: Observation) -> Action:
        all_ten.wait(30)
        with pytest.raises(SandboxUnreachableError):
            dg.run_episode(EPISODE, lambda _: DONE)
        with ThreadPoolExecutor(1) as own:
            for call in (lambda work: work(), lambda work: own.submit(work).result()):
                with pytest.raises(SandboxUnreachableError):
                    call(lambda: dg.run(RUN, 'x = 1'))
                assert call(lambda: dg.run_batch(RUN, ['x = 1'] * 2)).no_verdict_count == 2
        all_ten.wait(30)
        return DONE

    with ThreadPoolExecutor(10) as pool:
        agents = [acts, agent_object(acts)] * 5
        plays = [pool.submit(dg.run_episode, EPISODE, agent) for agent in agents]

    assert all(play.result()[1].passed for play in plays) and account.refused


async def test_no_episode_waits_in_asyncios_threads_for_rollouts_of_verl(
    verl: types.ModuleType,  # noqa: F811
    account: Account,
) -> None:
    """Their steps need those threads."""
    tool = verl.DeepGymSessionTool({'environment': 'x', 'mode': 'e2b'}, None)
    await asyncio.gather(*[tool._open(str(n), EPISODE) for n in range(10)])

    with pytest.raises(SandboxUnreachableError):
        await asyncio.to_thread(DeepGym(mode='e2b').run_episode, EPISODE, lambda _: DONE)

    assert all([(await tool.finish(str(n), score=True)).passed for n in range(10)])


@pytest.mark.parametrize('own', [1, 10])
def test_no_run_waits_beside_a_session_of_the_callers_own(account: Account, own: int) -> None:
    """The threads that wait could be those that have to play it."""
    account.first_refuses, dg = 1000, DeepGym(mode='e2b')
    sessions = [dg.session(EPISODE) for _ in range(own)]

    with ThreadPoolExecutor(10) as pool:
        others = [pool.submit(dg.run, RUN, 'x = 1') for _ in range(10 - own)]
        until(lambda: account.running == 10)
        assert dg.run_batch(RUN, ['x = 1'] * 8).no_verdict_count == 8
        assert account.refused == 8  # E2B was asked for each, and could have had a place.
        account.first_refuses = 0
        assert all(other.result().passed for other in others)

    for session in sessions:
        with session:
            session.start()
            assert session.step(DONE).done and session.score().passed


def test_only_these_open_a_sandbox_that_does_not_wait() -> None:
    """A trace and a server's session are played by others, and Harbor's _open is marked itself.
    Whatever else DeepGym opens, it opens with when_free, which has to know who plays."""
    opens = re.compile(r'(dg|self)\.(session|trace|open_sandbox)$|env\._open$|^_Session$')
    calls = [
        (path.name, ast.unparse(node.func), node)
        for path in Path(deepgym.__file__).parent.rglob('*.py')
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8')))
        if isinstance(node, ast.Call)
    ]

    assert {(file, name) for file, name, _ in calls if opens.search(name)} == {
        ('core.py', 'self.session'),
        ('routes.py', 'dg.session'),
        ('environment.py', 'dg.open_sandbox'),
    }
    assert {
        (file, ast.unparse(call.args[0]), ast.unparse(option.value))
        for file, _, call in calls
        for option in call.keywords
        if option.arg == 'player'
    } == {
        ('core.py', 'self.open_sandbox', 'NOBODY'),
        ('benchmark_envs.py', 'dg.open_sandbox', 'NOBODY'),
        ('environment.py', 'env._open', 'NOBODY'),
        ('screen_start.py', 'dg.session', 'NOBODY'),
        ('verl_tool.py', 'self._dg.session', 'ASYNCIO'),
    }
