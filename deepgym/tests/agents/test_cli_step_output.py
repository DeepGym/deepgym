"""A CLI agent whose own files block the step verifier's output, after its CLI ran.

Only a refusal before the CLI starts (an ``IncompatibleTaskError``) reaches the caller.
Anything the agent's files cause once it has acted is its judged 0, so it can't trade
that 0 for a run with no verdict.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from pydantic import JsonValue

from deepgym.agents.base import Budget, play_episode
from deepgym.agents.cli import ClaudeCodeAgent, CodexAgent
from deepgym.cli_runtime import CliExecution, CliRequest
from deepgym.exceptions import ActionError
from deepgym.models import MultiTurnEnvironment
from deepgym.session import Session
from tests.agents.test_cli import SetupWriterBackend


class BlockedStepOutputBackend(SetupWriterBackend):
    """A CLI that ran to the end and left a folder where the step output file goes."""

    def run_cli(
        self, request: CliRequest, consume: Callable[[dict[str, JsonValue]], str | None]
    ) -> CliExecution:
        self.events.append('ran')
        return CliExecution(
            events=(),
            output='',
            exit_code=0,
            stop_reason=None,
            cli_version=request.supported_version,
        )

    def write_file(self, path: str, content: bytes) -> None:
        # As SandboxBackend.write_file says it: the agent's own files are in the way.
        raise ActionError(f'Failed to write {path}: Is a directory')


@pytest.mark.parametrize('agent_type', [ClaudeCodeAgent, CodexAgent])
def test_the_agents_files_blocking_the_step_output_are_its_judged_zero(
    agent_type: type[ClaudeCodeAgent] | type[CodexAgent],
) -> None:
    backend = BlockedStepOutputBackend()
    env = MultiTurnEnvironment(
        task='task',
        cli_provider_egress=True,
        step_verifier_code='print(1.0)',
        final_verifier_code='return 1.0',
    )
    agent = agent_type(model='m', api_key='fixture-key', allow_model_credentials=True)

    result, grade = play_episode(Session(env, backend), agent, task='task', budget=Budget())

    assert result.termination_reason == 'error'
    assert (grade.error_type, grade.has_verdict, grade.score) == (
        'policy_sandbox_failure',
        True,
        0.0,
    )
    assert 'Failed to write _step_output.txt' in grade.output
    assert 'verify' not in backend.events  # the failed step fixed the result
