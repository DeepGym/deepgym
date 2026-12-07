"""A CLI agent's teardown that fails once the agent acted: scored unless the provider failed."""

import pytest

from deepgym import cli_runtime
from deepgym.agents.base import Budget
from deepgym.agents.cli import ClaudeCodeAgent
from deepgym.exceptions import SandboxDiedError, SandboxUnreachableError
from deepgym.models import Action, MultiTurnEnvironment, RunResult
from deepgym.sandboxes import ExecResult, SandboxTimeoutError
from deepgym.session import SandboxBackend, Session, VerifierOutput
from tests.test_sandboxes import _USERS, FakeSandbox

# How stopping the agent's processes can fail, and whether the episode keeps a verdict.
# Only the provider or the network failing is ours; the agent may be why for the rest.
FAILURES = {
    'provider-unreachable': False,
    'timed-out': True,
    'sandbox-died': True,
    'namespace-did-not-end': True,
}


def _teardown_failure(kind: str) -> Exception | ExecResult:
    return {
        'provider-unreachable': SandboxUnreachableError('sandbox provider unreachable'),
        'timed-out': SandboxTimeoutError('Command exceeded 30s timeout'),
        'sandbox-died': SandboxDiedError('the sandbox stopped'),
        'namespace-did-not-end': ExecResult(1, 'Agent PID namespace did not terminate'),
    }[kind]


def _session(monkeypatch: pytest.MonkeyPatch, kind: str) -> tuple[Session, list[str]]:
    """A session whose every agent teardown fails as *kind* says; the list logs grading."""
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    answered = backend.exec_trusted
    graded: list[str] = []

    def execute(command: str, timeout: int) -> ExecResult:
        if 'control.py stop' not in command:
            return answered(command, timeout)
        failure = _teardown_failure(kind)
        if isinstance(failure, ExecResult):
            return failure
        raise failure

    def verify(*args: object, **kwargs: object) -> VerifierOutput:
        graded.append('verify')
        return VerifierOutput(0, '{"score":1.0,"passed":true}', '')

    monkeypatch.setattr(backend, 'exec_trusted', execute)
    monkeypatch.setattr(backend, 'verify', verify)
    environment = MultiTurnEnvironment(
        task='task', final_verifier_code='print(1)', cli_provider_egress=True
    )
    return Session(environment, backend), graded


def _assert_outcome(grade: RunResult, graded: list[str], verdict: bool) -> None:
    # Agent processes may still be running, so the verifier never looks at the state.
    assert graded == []
    assert grade.has_verdict is verdict
    assert grade.score == 0 and not grade.passed
    assert grade.error_type == ('policy_sandbox_failure' if verdict else 'sandbox_error')


@pytest.mark.parametrize(('kind', 'verdict'), FAILURES.items(), ids=FAILURES)
def test_a_teardown_failure_after_the_cli_ran(monkeypatch, kind: str, verdict: bool) -> None:
    session, graded = _session(monkeypatch, kind)
    finished = {'data': '', 'status': {'exit_code': 0, 'stop_reason': None}, 'started': True}
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: finished)
    initial = session.start()
    agent = ClaudeCodeAgent(model='m', api_key='fixture-key', allow_model_credentials=True)

    result = agent.run(session, initial, task='task', budget=Budget())

    _assert_outcome(session.score(), graded, verdict)
    assert result.termination_reason == ('error' if verdict else 'provider_error')


@pytest.mark.parametrize(('kind', 'verdict'), FAILURES.items(), ids=FAILURES)
def test_a_teardown_failure_after_bash_steps(monkeypatch, kind: str, verdict: bool) -> None:
    session, graded = _session(monkeypatch, kind)
    initial = session.start()
    session.step(Action(action_type='bash', content='sleep 1000 &'))
    agent = ClaudeCodeAgent(model='m', api_key='fixture-key', allow_model_credentials=True)

    # A zero spend limit starts no CLI: the CLI agent's own teardown is the first one.
    result = agent.run(session, initial, task='task', budget=Budget(max_cost_usd=0))

    _assert_outcome(session.score(), graded, verdict)
    assert result.termination_reason == 'cost_budget'
