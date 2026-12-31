"""Exercise the public runner without optional SDKs or remote sandboxes."""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym import Action, DeepGym, MultiTurnEnvironment
from deepgym.agents.base import Agent, AgentResult, Budget, BudgetTracker, play_episode
from deepgym.exceptions import SandboxError
from deepgym.models import Observation, Trajectory
from deepgym.session import LocalBackend, Session
from deepgym.traces import load_trace
from tests.agents.test_api import local_trace


class DoneAgent:
    def run(
        self, session: Session, initial: Observation, *, task: str, budget: Budget
    ) -> AgentResult:
        assert initial.step == 0
        assert task == 'finish'
        assert budget.max_turns == 2
        session.step(Action(action_type='done'))
        return AgentResult(trajectory=session.trajectory, termination_reason='completed')


def test_public_import_needs_no_provider_sdk() -> None:
    source = str(Path(__file__).resolve().parents[2] / 'src')
    checked = subprocess.run(
        [
            sys.executable,
            '-c',
            'import sys; import deepgym.agents; '
            'assert "anthropic" not in sys.modules; assert "openai" not in sys.modules',
        ],
        env={**os.environ, 'PYTHONPATH': source, 'PYTHONDONTWRITEBYTECODE': '1'},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert checked.returncode == 0, checked.stderr


def test_harness_runner_returns_agent_result_and_grade() -> None:
    result, grade = DeepGym(mode='local').run_episode(
        MultiTurnEnvironment(task='finish'), DoneAgent(), budget=Budget(max_turns=2)
    )
    assert isinstance(result, AgentResult)
    assert result.trajectory.final_observation.done
    assert grade.score == 0


def test_an_omitted_budget_limits_nothing() -> None:
    seen: list[Budget] = []

    class Recorder:
        def run(
            self, session: Session, initial: Observation, *, task: str, budget: Budget
        ) -> AgentResult:
            seen.append(budget)
            session.step(Action(action_type='done'))
            return AgentResult(trajectory=session.trajectory, termination_reason='completed')

    DeepGym(mode='local').run_episode(MultiTurnEnvironment(task='finish'), Recorder())

    assert seen == [Budget(max_turns=None, max_seconds=None, max_cost_usd=None)]


def test_legacy_callable_keeps_trajectory_return() -> None:
    result, _ = DeepGym(mode='local').run_episode(
        MultiTurnEnvironment(task='finish'), lambda obs: Action(action_type='done')
    )
    assert isinstance(result, Trajectory)


def test_legacy_callable_cannot_silently_ignore_budget() -> None:
    with pytest.raises(ValueError, match='budget requires'):
        DeepGym(mode='local').run_episode(
            MultiTurnEnvironment(task='finish'),
            lambda obs: Action(action_type='done'),
            budget=Budget(),
        )


class StoppedAgent:
    """An agent of the caller's own that builds its AgentResult directly."""

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def run(
        self, session: Session, initial: Observation, *, task: str, budget: Budget
    ) -> AgentResult:
        session.step(Action(action_type='done'))
        return AgentResult(
            trajectory=session.trajectory, termination_reason=self.reason, error='stopped'
        )


@pytest.mark.parametrize('reason', ['provider_error', 'setup_error'])
def test_any_agent_that_stopped_through_no_policy_fault_gets_no_verdict(reason: str) -> None:
    """Enforced where every agent's run is scored, not only for agents that use our helper."""
    env = MultiTurnEnvironment(task='finish', final_verifier_code='print(1.0)')

    _, grade = DeepGym(mode='local').run_episode(env, StoppedAgent(reason), budget=Budget())

    assert not grade.has_verdict and grade.error_type == reason


@pytest.mark.parametrize(
    'reason', ['output_limit', 'token_limit', 'turn_budget', 'time_budget', 'cost_budget']
)
def test_a_run_cut_short_at_a_bound_is_graded_as_truncated(reason: str) -> None:
    """A reply the provider ended at a token limit is the policy's output: scored, not masked."""
    passes = 'import json\nprint(json.dumps({"score": 1.0, "passed": True}))'
    env = MultiTurnEnvironment(task='finish', final_verifier_code=passes)

    _, grade = DeepGym(mode='local').run_episode(env, StoppedAgent(reason), budget=Budget())

    assert grade.has_verdict and grade.truncated


@pytest.mark.parametrize('reason', ['completed', 'error', 'refusal'])
def test_a_run_that_stopped_on_its_own_is_not_truncated(reason: str) -> None:
    passes = 'import json\nprint(json.dumps({"score": 1.0, "passed": True}))'
    env = MultiTurnEnvironment(task='finish', final_verifier_code=passes)

    _, grade = DeepGym(mode='local').run_episode(env, StoppedAgent(reason), budget=Budget())

    assert grade.has_verdict and not grade.truncated


class FailingAgent:
    """One whose step fails. As the agents here it says only which kind of error that was."""

    def run(
        self, session: Session, initial: Observation, *, task: str, budget: Budget
    ) -> AgentResult:
        with pytest.raises(SandboxError):
            session.step(Action(action_type='bash', content='true'))
        return AgentResult(
            trajectory=session.trajectory, termination_reason='error', error='SandboxError'
        )


@pytest.mark.parametrize(
    ('agent', 'why'),
    [(StoppedAgent('error'), 'stopped'), (FailingAgent(), 'SandboxError: disk full')],
    ids=['as-the-agent-says', 'a-step-that-failed'],
)
def test_the_trace_says_what_ended_the_run(
    agent: Agent, why: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(LocalBackend, 'exec', Mock(side_effect=SandboxError('disk full')))

    with local_trace(MultiTurnEnvironment(task='finish'), tmp_path / 'trace.jsonl') as session:
        play_episode(session, agent, task='finish', budget=Budget())

    assert load_trace(session.path).error == why


class OutOfBudgetAgent:
    """Stops through the shared tracker, as the built-in agents do."""

    def run(
        self, session: Session, initial: Observation, *, task: str, budget: Budget
    ) -> AgentResult:
        session.step(Action(action_type='done'))
        return BudgetTracker(budget).result(session, 'cost_budget')


@pytest.mark.parametrize('traced', [False, True])
def test_a_session_scored_by_its_caller_keeps_the_cut(
    traced: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scoring the session yourself, outside run_episode, still shows the budget stop."""
    from deepgym.traces import AgentMeta, load_trace

    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path))
    passes = 'import json\nprint(json.dumps({"score": 1.0, "passed": True}))'
    env = MultiTurnEnvironment(task='finish', final_verifier_code=passes)
    dg = DeepGym(mode='local')

    with dg.trace(env, AgentMeta(name='t')) if traced else dg.session(env) as session:
        OutOfBudgetAgent().run(session, session.start(), task=env.task, budget=Budget())
        grade = session.score()

    assert grade.has_verdict and grade.truncated
    if traced:
        assert load_trace(session.path).result.truncated
