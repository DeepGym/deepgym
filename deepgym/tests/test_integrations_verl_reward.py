"""DeepGymAgentLoop's reward switch: the verifier's score, or 1.0 only for a pass."""

from __future__ import annotations

import asyncio
import json
import types

import pytest

from deepgym.models import MultiTurnEnvironment
from tests.test_integrations_verl_tool import _tool, verl  # noqa: F401 - the stand-in verl

CALLS = [{'action_type': 'bash', 'content': 'true'}, {'action_type': 'done'}]


def _env(score: float, passed: bool) -> MultiTurnEnvironment:
    """An env whose final verifier reads the work directory, then gives this verdict."""
    verdict = json.dumps({'score': score, 'passed': passed})
    return MultiTurnEnvironment(
        task='t', final_verifier_code=f'import os\nos.listdir(".")\nprint({verdict!r})\n'
    )


@pytest.mark.parametrize(
    ('reward', 'score', 'passed', 'expected'),
    [('score', 0.5, False, 0.5), ('passed', 0.5, False, 0.0), ('passed', 1.0, True, 1.0)],
)
def test_reward_is_the_score_or_the_pass(
    verl: types.ModuleType,  # noqa: F811 - the fixture imported above
    monkeypatch: pytest.MonkeyPatch,
    reward: str,
    score: float,
    passed: bool,
    expected: float,
) -> None:
    monkeypatch.setattr(verl, 'load_environment', lambda name, variant=0: _env(score, passed))
    loop = verl.DeepGymAgentLoop([_tool(verl)], CALLS, reward=reward)

    output = asyncio.run(loop.run({}, tools_kwargs={}))
    assert output.reward_score == expected
    info = output.extra_fields['reward_extra_info']
    assert (info['score'], info['passed']) == (score, float(passed))


@pytest.mark.parametrize('reward', ['score', 'passed'])
def test_a_rollout_without_a_verdict_is_masked_whatever_its_score(
    verl: types.ModuleType,  # noqa: F811 - the fixture imported above
    monkeypatch: pytest.MonkeyPatch,
    reward: str,
) -> None:
    # The verifier reports its own failure, with a score of 0.5 beside it: no verdict.
    failed = json.dumps({'score': 0.5, 'passed': True, 'error_type': 'verifier_error'})
    env = MultiTurnEnvironment(
        task='t', final_verifier_code=f'print({failed!r})\nraise SystemExit(2)\n'
    )
    monkeypatch.setattr(verl, 'load_environment', lambda name, variant=0: env)
    loop = verl.DeepGymAgentLoop([_tool(verl)], CALLS, False, reward=reward)

    output = asyncio.run(loop.run({}, tools_kwargs={}))
    assert output.response_mask == [0, 0, 0]
    assert output.reward_score == 0.0
    info = output.extra_fields['reward_extra_info']
    assert (info['score'], info['passed'], info['error']) == (0.0, 0.0, 1.0)


def test_a_rollout_without_a_tool_call_is_not_a_pass(
    verl: types.ModuleType,  # noqa: F811 - the fixture imported above
) -> None:
    loop = verl.DeepGymAgentLoop([_tool(verl)], [], reward='passed')

    output = asyncio.run(loop.run({}, tools_kwargs={}))
    assert output.reward_score == 0.0
    assert output.extra_fields['reward_extra_info']['passed'] == 0.0


def test_reward_takes_only_score_or_passed(verl: types.ModuleType) -> None:  # noqa: F811
    with pytest.raises(ValueError, match="'score' or 'passed'"):
        verl.DeepGymAgentLoop([], [], reward='fraction')
