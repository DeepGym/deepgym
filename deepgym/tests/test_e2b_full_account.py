"""What else a full E2B account concerns: Harbor's second sandbox, verl's rollouts, a deletion."""

from __future__ import annotations

import asyncio
import sys
import types
from pathlib import Path
from threading import Event

import pytest

from deepgym import DeepGym
from deepgym.agents import CodexAgent
from deepgym.agents.base import Budget, play_episode
from deepgym.exceptions import SessionClosedError
from deepgym.sandboxes.places import Places
from deepgym.traces import AgentMeta
from tests.e2b_account import Account, e2b_account, until  # noqa: F401
from tests.harbor_cli_support import StandIn, _task, cli_service  # noqa: F401
from tests.test_integrations_verl_tool import ENV, WRITE_AND_FINISH, verl  # noqa: F401
from tests.test_sandboxes import provider_box


@pytest.mark.parametrize('limit', [1, 2])
def test_a_cli_run_leaves_its_sandbox_only_if_its_grader_has_to_wait(
    service: StandIn,
    account: Account,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    limit: int,
) -> None:
    """Whatever is read from it, for the trace too, is read before."""
    account.limit, start = limit, service.create
    monkeypatch.setattr(
        'deepgym.sandboxes.sandbox_class',
        lambda name: lambda *asked, **options: account.host(start(*asked, **options)),
    )
    agent = CodexAgent(model='fixture-model', api_key='test-key', allow_model_credentials=True)
    env = _task(tmp_path)

    with DeepGym(mode='e2b').trace(env, AgentMeta(name='codex', model='fixture-model')) as run:
        _, grade = play_episode(run, agent, task=env.task, budget=Budget())
        assert grade.passed and service.agent.deleted is (limit == 1)
        if limit == 1:
            with pytest.raises(SessionClosedError):
                run.score()

    assert account.running == 0


async def test_a_cancelled_rollout_leaves_the_line(
    verl: types.ModuleType,  # noqa: F811 - the fixture imported above
    account: Account,
) -> None:
    account.running = 10
    tool = verl.DeepGymSessionTool({'environment': 'x', 'mode': 'e2b'}, None)
    rollout = asyncio.create_task(verl.DeepGymAgentLoop([tool], WRITE_AND_FINISH).run({}))
    line = sys.modules['deepgym.sandboxes'].E2B_SANDBOXES._line
    await asyncio.to_thread(until, lambda: line)

    rollout.cancel()

    await asyncio.to_thread(until, lambda: not line)


async def test_a_sandbox_that_comes_as_its_rollout_is_cancelled_is_deleted(
    verl: types.ModuleType,  # noqa: F811 - the fixture imported above
    account: Account,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool, started = verl.DeepGymSessionTool({'environment': 'x', 'mode': 'e2b'}, None), Event()
    start = tool._start
    monkeypatch.setattr(tool, '_start', lambda env: (start(env), started.set())[0])
    opening = asyncio.create_task(tool._open('episode', ENV))
    await asyncio.sleep(0)

    assert started.wait(30) and account.running == 1  # asyncio stands still here.
    opening.cancel()

    await asyncio.to_thread(until, lambda: not account.running)


@pytest.mark.parametrize('answers', [True, False])
def test_a_deleted_sandbox_has_no_place(monkeypatch: pytest.MonkeyPatch, answers: bool) -> None:
    box, _, _ = provider_box(monkeypatch, 'e2b')
    line = Places()
    monkeypatch.setattr(sys.modules[type(box).__module__], 'E2B_SANDBOXES', line)
    line.take(lambda: box)
    if not answers:
        monkeypatch.setattr(box._sandbox, 'kill', lambda **options: 1 / 0)

    assert [box.delete(), box.delete()] == [answers] * 2 and not line._open and line._freed == 1
