"""A CLI run that is refused never counts against the policy: no CLI ran.

The session refuses it before a step is recorded, so the episode is not ended as a failure
of the policy, and a CLI agent's episode has no verdict.
"""

from pathlib import Path

import pytest

from deepgym import cli_runtime
from deepgym.agents.base import Budget, play_episode
from deepgym.agents.cli import ClaudeCodeAgent
from deepgym.exceptions import SandboxError
from deepgym.models import MultiTurnEnvironment
from deepgym.session import SandboxBackend, Session
from deepgym.traces import load_trace
from tests.test_cli_runtime import _session, request
from tests.test_sandboxes import _USERS, FakeSandbox
from tests.test_traces_agents import make_trace


@pytest.mark.parametrize(
    ('network_blocked', 'opted_in', 'refusal'),
    # A provider that blocks the network itself (Docker) leaves the sandbox no namespace.
    [(True, True, 'retained isolated namespace'), (False, False, 'model-readable')],
    ids=['sandbox-cannot-isolate-it', 'key-exposure-not-acknowledged'],
)
def test_a_session_refuses_a_cli_run_before_a_step_is_recorded(
    network_blocked: bool, opted_in: bool, refusal: str
) -> None:
    session = _session(SandboxBackend(FakeSandbox(network_blocked, [_USERS])))
    with pytest.raises(SandboxError, match=refusal):
        session.run_cli(request(allow_model_credentials=opted_in), lambda event: None)
    assert session.trajectory.steps == []
    assert not session.done


def test_a_session_refuses_a_request_changed_after_its_checks_before_a_step_is_recorded() -> None:
    session = _session(SandboxBackend(FakeSandbox(False, [_USERS])))
    changed = request()
    changed.env['LD_PRELOAD'] = '/tmp/evil.so'  # frozen=True does not freeze the dict
    with pytest.raises(ValueError, match='only a non-empty ANTHROPIC_API_KEY'):
        session.run_cli(changed, lambda event: None)
    assert session.trajectory.steps == []
    assert not session.done


def test_a_request_corrected_after_a_refusal_runs_as_the_first_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ran = {'data': '', 'status': {'exit_code': 0, 'stop_reason': None}, 'started': True}
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: ran)
    session = _session(SandboxBackend(FakeSandbox(False, [_USERS])))
    with pytest.raises(SandboxError, match='model-readable'):
        session.run_cli(request(allow_model_credentials=False), lambda event: None)

    session.run_cli(request(), lambda event: None)

    assert session.trajectory.final_observation.step == 1


def test_a_cli_agent_on_a_sandbox_that_cannot_isolate_it_gets_no_verdict() -> None:
    environment = MultiTurnEnvironment(
        task='task', final_verifier_code='print(1)', cli_provider_egress=True
    )
    session = Session(environment, SandboxBackend(FakeSandbox(True, [_USERS])))
    agent = ClaudeCodeAgent(model='m', api_key='fixture-key', allow_model_credentials=True)
    with pytest.raises(SandboxError, match='retained isolated namespace'):
        play_episode(session, agent, task='task', budget=Budget())
    assert session.trajectory.steps == []
    assert not session.score().has_verdict


def test_a_trace_holds_a_refused_cli_run_as_an_action_that_was_not_applied(tmp_path: Path) -> None:
    path = tmp_path / 'episode.jsonl'
    with pytest.raises(SandboxError, match='retained isolated namespace'):
        with make_trace(path, SandboxBackend(FakeSandbox(True, [_USERS]))) as traced:
            traced.start()
            traced.run_cli(request(), lambda event: None)
    # The trace lists what was asked for, marked as not applied.
    assert [step.applied for step in load_trace(path).steps] == [False]
