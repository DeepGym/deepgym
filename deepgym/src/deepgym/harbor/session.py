"""Live CLI sessions on a Harbor task, graded by the same runner as a Bash submission."""

from __future__ import annotations

import time
from contextlib import ExitStack
from typing import TYPE_CHECKING

from deepgym.cli_runtime import CLI_EGRESS_HOSTS, CliExecution, CliRequest, EventObserver
from deepgym.exceptions import DeepGymError, IncompatibleTaskError
from deepgym.harbor.agent import agent_backend, collect_submission
from deepgym.harbor.collect import run_hooks
from deepgym.harbor.environment import HarborEnvironment
from deepgym.harbor.outcomes import failure_metrics, with_conditions
from deepgym.harbor.snapshot import check_snapshot_workdir
from deepgym.models import MultiTurnEnvironment, RunResult
from deepgym.sandbox import error_result
from deepgym.sandboxes import open_sandbox
from deepgym.session import SandboxBackend, Session

if TYPE_CHECKING:
    from deepgym.core import DeepGym


class HarborSession(Session):
    """Run the supervised CLI on the task image. Only a stopped agent can be graded."""

    _backend: SandboxBackend

    def __init__(self, dg: DeepGym, env: HarborEnvironment) -> None:
        provider = dg.backend
        env.check_backend(provider, strict=dg.strict, cli=True)
        agent, self._grader, self._snapshot = env.phases(dg)
        self._dg = dg
        from deepgym.sandboxes.e2b.images import check_allocation, cli_template

        assert agent.image is not None
        image = cli_template(agent.image, env.harbor_task.resources)
        episode = MultiTurnEnvironment(
            name=env.name,
            task=env.task,
            image=image,
            allowed_actions={'cli'},
            cli_provider_egress=True,
        )
        self._conditions = agent.conditions(dg, snapshot=self._snapshot)
        self._agent_timeout = env.harbor_task.agent_timeout_sec
        online = self._conditions.agent_network
        box = open_sandbox(
            provider,
            image,
            () if online else CLI_EGRESS_HOSTS,
            internet=online,
            resources=env.harbor_task.resources,
        )
        check_allocation(box, env.harbor_task.resources)
        backend = agent_backend(box, env.harbor_task, self._conditions, isolate_processes=True)
        backend.cli_internet = online
        super().__init__(episode, backend)
        self._trajectory.harbor = self._conditions

    def run_cli(self, request: CliRequest, on_event: EventObserver) -> CliExecution:
        """Apply Harbor's credential policy and the earlier of the two deadlines."""
        if self._dg.strict and (request.relay is None or request.allow_model_credentials):
            raise IncompatibleTaskError(
                'Strict Harbor sessions require host_relay=True without allow_model_credentials'
            )
        limit = 'Budget.max_seconds'
        if self._agent_timeout is not None and (
            request.timeout is None or self._agent_timeout < request.timeout
        ):
            request = request.model_copy(update={'timeout': self._agent_timeout})
            limit = 'agent.timeout_sec'
        result = super().run_cli(request, on_event)
        if result.stop_reason == 'time_budget' and request.timeout is not None:
            self._conditions = self._conditions.model_copy(update={'time_limit': limit})
            self._trajectory.harbor = self._conditions
        return result

    def _score(self) -> RunResult:
        result = self._grade()
        if result.metrics and 'process_context' in result.metrics:
            return result
        return with_conditions(result, self._conditions)

    def _grading_failure(self, exc: Exception, phase: str) -> RunResult:
        # Snapshot boot and setup failures on the submitted disk are already
        # judged by grade_submission. Clean grader and provider failures reach here.
        result = error_result(exc, self.sandbox_id) if phase == 'grader' else self._failure(exc)
        return result.model_copy(update={'metrics': failure_metrics(phase, exc)})

    def _make_room(self) -> None:
        """Close the session while it is graded. Nobody has a use for its sandbox any more."""
        self._closed = True
        self._backend.close()

    def _grade(self) -> RunResult:
        """Preserve abandoned episodes and collect files only after confirmed teardown."""
        if self._failed_result is not None:
            return self._failed_result
        self._check_open()
        if not self._cli_finalized or not self._backend.agent_stopped:
            raise DeepGymError('The Harbor CLI must finish and stop before grading')
        started = time.perf_counter()
        final = self.trajectory.final_observation
        metadata = final.metadata or {} if final else {}
        status = None if metadata.get('stop_reason') == 'time_budget' else metadata.get('exit_code')
        task = self._grader.harbor_task
        diagnostics: list[str] = []
        phase = 'collect'
        with ExitStack() as snapshots:
            try:
                run_hooks(self._backend, task, self._conditions, diagnostics)
                phase = 'snapshot' if self._snapshot else 'archive'
                if self._snapshot:
                    check_snapshot_workdir(self._backend)
                agent = collect_submission(
                    self._backend,
                    task.resolved_artifacts(self._backend.workdir),
                    status,
                    self._conditions,
                    snapshots if self._snapshot else None,
                    diagnostics,
                )
                phase = 'grader'
                agent = agent._replace(make_room=self._make_room)
                return self._grader.grade_submission(self._dg, agent, started)
            except Exception as exc:
                result = self._grading_failure(exc, phase)
                result.stderr = '\n'.join(filter(None, (*diagnostics, result.stderr)))
                return result
