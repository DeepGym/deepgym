"""What else a full E2B account concerns: Harbor's second sandbox, verl's rollouts, a deletion."""

from __future__ import annotations

import asyncio
import copy
import pickle
import sys
import types
from collections.abc import Callable
from pathlib import Path
from threading import Event

import pytest

from deepgym import DeepGym
from deepgym.agents import CodexAgent
from deepgym.agents.base import Budget, play_episode
from deepgym.exceptions import DeepGymError, SessionClosedError
from deepgym.sandboxes import Sandbox, open_sandbox
from deepgym.sandboxes.places import Places
from deepgym.traces import AgentMeta
from deepgym.who_waits import when_free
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


@pytest.fixture(name='both')
def two_tools(verl: types.ModuleType) -> tuple[list, list]:  # noqa: F811
    """Two tools with a sandbox each, and a call of each."""
    tools, calls = [], []
    for name in ('computer', 'phone'):
        schema = copy.deepcopy(verl.TOOL_SCHEMA)
        schema['function']['name'] = name
        schema = verl.OpenAIFunctionToolSchema(**schema)
        tools.append(verl.DeepGymSessionTool({'environment': 'x', 'mode': 'e2b'}, schema))
        calls.append(types.SimpleNamespace(name=name, arguments='{"action_type": "done"}'))
    return tools, calls


async def test_a_rollout_that_has_a_sandbox_waits_for_no_other(
    verl: types.ModuleType,  # noqa: F811 - the fixture imported above
    account: Account,
    both: tuple[list, list],
) -> None:
    """Ten rollouts that have one each would wait for each other, and this one for itself."""
    account.limit = 1

    with pytest.raises(DeepGymError, match='No verdict.* in a rollout only with the first one'):
        await asyncio.wait_for(verl.DeepGymAgentLoop(*both).run({}), 30)

    assert account.refused == 1 and not account.running


async def test_two_sandboxes_that_a_rollout_opens_in_one_turn_both_wait(
    verl: types.ModuleType,  # noqa: F811 - the fixture imported above
    account: Account,
    both: tuple[list, list],
) -> None:
    account.limit, (tools, calls) = 2, both
    first = await asyncio.to_thread(when_free, open_sandbox, 'e2b')
    rollout = asyncio.create_task(verl.DeepGymAgentLoop(tools, [calls]).run({}))
    await asyncio.to_thread(until, lambda: account.running == 2 and account.refused)

    first.delete()

    assert (await asyncio.wait_for(rollout, 30)).reward_score == 2 and not account.running


@pytest.mark.parametrize('of', [copy.deepcopy, lambda tool: pickle.loads(pickle.dumps(tool))])
async def test_a_copy_of_a_tool_opens_sandboxes(
    verl: types.ModuleType,  # noqa: F811 - the fixture imported above
    account: Account,
    of: Callable,
) -> None:
    tool = of(verl.DeepGymSessionTool({'environment': 'x', 'mode': 'e2b'}, None))

    await tool._open('episode', ENV)

    assert (await tool.finish('episode', score=True)).passed and not account.running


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
    monkeypatch.setattr(tool, '_start', lambda *asked: (start(*asked), started.set())[0])
    opening = asyncio.create_task(tool._open('episode', ENV))
    await asyncio.sleep(0)

    assert started.wait(30) and account.running == 1  # asyncio stands still here.
    opening.cancel()

    await asyncio.to_thread(until, lambda: not account.running)


@pytest.fixture
def at_e2b(monkeypatch: pytest.MonkeyPatch) -> tuple[Sandbox, Places]:
    """A sandbox of E2B's, and the line that knows it."""
    box, _, _ = provider_box(monkeypatch, 'e2b')
    line = Places('runs', 'sandboxes')
    monkeypatch.setattr(sys.modules[type(box).__module__], 'E2B_SANDBOXES', line)
    return line.take(lambda: box), line


def test_a_command_or_a_file_shows_that_something_happens(
    at_e2b: tuple[Sandbox, Places], monkeypatch: pytest.MonkeyPatch
) -> None:
    (box, line), happens = at_e2b, []
    for owner, name in ((box._sandbox.commands, 'run'), (box._sandbox.files, 'write')):
        call = getattr(owner, name)

        def noted(*args: object, call: Callable = call, **options: object) -> object:
            happens.append(len(line._at_work))
            return call(*args, **options)

        monkeypatch.setattr(owner, name, noted)

    for act in (lambda: box.exec('true'), lambda: box.upload(b'x', '/x')):
        line._moved = 0
        act()
        assert set(happens) == {1} and line._moved and not line._at_work
        happens.clear()


@pytest.mark.parametrize('answers', [True, False])
def test_a_deleted_sandbox_has_no_place(
    at_e2b: tuple[Sandbox, Places], monkeypatch: pytest.MonkeyPatch, answers: bool
) -> None:
    box, line = at_e2b
    if not answers:
        monkeypatch.setattr(box._sandbox, 'kill', lambda **options: 1 / 0)

    assert [box.delete(), box.delete()] == [answers] * 2 and not line._open and line._freed == 1
