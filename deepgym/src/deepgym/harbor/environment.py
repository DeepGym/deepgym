"""A Harbor task as a single-turn DeepGym environment."""

from __future__ import annotations

import base64
import math
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

from deepgym.answer_clock import making_a_sandbox
from deepgym.exceptions import ActionError, IncompatibleTaskError
from deepgym.harbor.agent import ISOLATED, AgentRun, run_agent
from deepgym.harbor.grading import grade
from deepgym.harbor.images import agent_image, verifier_image
from deepgym.harbor.outcomes import grader_setup, setup_zero, with_conditions
from deepgym.harbor.output_folder import OutputsNotPlacedError
from deepgym.harbor.snapshot import use_snapshot
from deepgym.harbor.task import HarborTask, makers_difficulty, pack_files
from deepgym.models import Environment, HarborConditions, RunResult
from deepgym.sandbox import build_run_result
from deepgym.sandboxes import Sandbox, open_sandbox
from deepgym.sandboxes.protocol import E2B_SNAPSHOT_MODE, LIFETIMES_S, SandboxResources
from deepgym.who_waits import NOBODY, when_free

if TYPE_CHECKING:
    from deepgym.core import DeepGym

_REFERENCE_HEADER = 'solution=/solution\n'
RUN_SOLUTION = 'bash "$solution/solve.sh"\n'
"""The last line of a task's reference script. QA looks at the machine right before it."""


class HarborEnvironment(Environment):
    """One Harbor task: the model output is a bash script, and tests/test.sh scores it.

    On E2B and Modal, the agent follows the task user and network unless E2B strict
    mode selects an isolated, offline user (:func:`~deepgym.harbor.agent.run_agent`),
    and DeepGym grades submitted work in a fresh sandbox from the verifier's image, or the
    agent image when no verifier image is supplied (:func:`~deepgym.harbor.grading.grade`).
    Local mode has no sandbox, so it refuses.

    Example:
        >>> env = HarborEnvironment.from_dir(Path('tasks/hello-world'))
        >>> DeepGym(mode='e2b').run(env, 'echo hello > /app/hello.txt').score
        1.0
    """

    verifier_code: str = 'return 0.0'
    """Placeholder the base model requires; tests/test.sh does the scoring."""

    harbor_task: HarborTask
    """The task folder this environment runs."""

    @classmethod
    def from_task(cls, task: HarborTask) -> HarborEnvironment:
        """Wrap *task*, named after its folder."""
        return cls(
            name=task.name,
            task=task.instruction,
            type='tool-use',
            language='bash',
            domain='terminal',
            tags=['harbor'],
            image=task.docker_image,
            timeout=math.ceil(task.verifier_timeout_sec),
            harbor_task=task,
        )

    @classmethod
    def from_dir(cls, path: Path) -> HarborEnvironment:
        """Read the task folder at *path* and wrap it, with the difficulty that its maker states.

        Raises:
            ValueError: If the folder isn't a valid Harbor task.
        """
        env, word = cls.from_task(HarborTask.from_dir(path)), makers_difficulty(path)
        return env.model_copy(update={'difficulty': word}) if word else env

    @property
    def reference_solution(self) -> str | None:
        """A reference script that unpacks solution/ at Harbor's absolute solution path."""
        if not self.harbor_task.solution:
            return None
        archive = base64.b64encode(pack_files(self.harbor_task.solution)).decode('ascii')
        return (
            _REFERENCE_HEADER
            + f'echo \'{archive}\' | base64 -d | tar -xzf - -C "$solution" || exit 1\n'
            + RUN_SOLUTION
        )

    def run_agent_phase(
        self, dg: DeepGym, script: str, *, snapshots: ExitStack | None = None
    ) -> AgentRun | RunResult:
        """Run only the agent phase, returning its archived submission for QA or grading."""
        env = self._agent_environment(dg)
        reference = self.reference_solution if script.startswith(_REFERENCE_HEADER) else None
        conditions = env.conditions(dg, snapshot=snapshots is not None)
        online = conditions.agent_network
        return run_agent(
            when_free(env._open, dg, online, self.harbor_task.resources, player=NOBODY),
            env._transfer_task(dg),
            script,
            conditions=conditions,
            isolate_processes=dg.backend == 'e2b' and dg.strict,
            snapshots=snapshots,
            prepare_solution=reference is not None
            and script.startswith(reference.removesuffix(RUN_SOLUTION)),
        )

    def conditions(self, dg: DeepGym, *, snapshot: bool = False) -> HarborConditions:
        """Resolve both script and CLI policy after the image has been pinned."""
        task = self.harbor_task
        conditions = ISOLATED
        if dg.backend in ('e2b', 'modal') and not dg.strict:
            user = task.agent_user if task.agent_user is not None else 'root'
            conditions = HarborConditions(
                agent_user=user, agent_network=task.agent_allow_internet, process_context='vm'
            )
        if snapshot:
            return conditions.model_copy(update={'snapshot_mode': E2B_SNAPSHOT_MODE})
        return conditions

    def phases(self, dg: DeepGym) -> tuple[HarborEnvironment, HarborEnvironment, bool]:
        """Resolve both images and decide whether the grader needs the final filesystem."""
        agent = self._agent_environment(dg)
        verifier = verifier_image(agent, dg)
        return agent, verifier, use_snapshot(dg.backend, self.harbor_task, verifier is agent)

    @staticmethod
    def check_backend(provider: str, *, strict: bool, cli: bool = False) -> None:
        """Refuse unsupported isolation before opening a sandbox or queuing a job."""
        if provider == 'modal' and strict:
            raise IncompatibleTaskError(
                'Strict Harbor runs need PID and network namespaces unavailable on Modal. Use E2B.'
            )
        if cli and provider != 'e2b':
            raise IncompatibleTaskError(
                f'Harbor CLI sessions require E2B. The {provider} provider cannot run them.'
            )

    def check_grader_network(self, provider: str) -> None:
        """Refuse a task whose tests would run offline though they ask for a network.

        Harbor's providers enforce a task's network or reject it. A Docker grader here has
        no network, and DeepGym can't hold an E2B or Modal grader to an allowlist, so it
        gives one none. Graded offline, a correct answer could score 0 when the tests
        download what they need.
        """
        network = self.harbor_task.verifier_network
        cloud_offline = provider in ('e2b', 'modal') and network == 'allowlist'
        if network != 'no-network' and (provider == 'docker' or cloud_offline):
            raise IncompatibleTaskError(
                f'The task\'s tests ask for network_mode "{network}" (public when the task '
                f'sets none), and a {provider} grader here would run them with no network. '
                'Use a provider that gives them one, or set [verifier] network_mode = '
                '"no-network" if they need none.'
            )

    def check_lifetime(self, provider: str) -> None:
        """Refuse a task whose agent may run until its sandbox is gone.

        A provider retires a sandbox at the end of its lifetime, which starts at creation,
        before setup. An agent given that long, with the verifier's timeout on top for the
        setup and collection around it, could lose its work before grading. The check reads
        the task's own timeouts, whatever deadline the run sets, and only when the task sets
        ``[agent] timeout_sec``: without it a script gets 1800 s and a CLI session no limit
        but its run's own.
        """
        lifetime = LIFETIMES_S.get(provider)
        agent, verifier = self.harbor_task.agent_timeout_sec, self.harbor_task.verifier_timeout_sec
        if lifetime is None or agent is None or agent + verifier < lifetime:
            return
        raise IncompatibleTaskError(
            f'Task {self.name} gives its agent {agent:g} s and its verifier {verifier:g} s '
            f'([agent] and [verifier] timeout_sec), {agent + verifier:g} s in all, which '
            f"reaches {provider}'s sandbox lifetime of {lifetime} s: the sandbox could be gone "
            'before grading. Lower [agent] timeout_sec so the two add up to less than '
            f'{lifetime} s.'
        )

    def _open(self, dg: DeepGym, online: bool, resources: SandboxResources) -> Sandbox:
        """Request the phase minimums on Modal and check E2B's template allocation."""
        if dg.backend == 'modal' and resources != SandboxResources():
            return open_sandbox('modal', self.image, internet=online, resources=resources)
        box = dg.open_sandbox(self, internet=True) if online else dg.open_sandbox(self)
        if dg.backend == 'e2b' and resources != SandboxResources():
            from deepgym.sandboxes.e2b.images import check_allocation

            check_allocation(box, resources)
        return box

    def run_with_deepgym(self, dg: DeepGym, model_output: str, **kwargs: object) -> RunResult:
        """Run *model_output* as the agent's bash script, then grade the result.

        A nonzero script exit sets ``error_type='solution_error'``. The grader still
        scores the workspace; ``metrics['agent_exit_code']`` records the script's status.

        Args:
            dg: Client whose backend runs the agent and the grader.
            model_output: The bash script.
            **kwargs: Ignored; benchmark routing passes them to every environment.

        Raises:
            DeepGymError: If no image can be booted for the task on this backend.
            IncompatibleTaskError: In local mode.
            SandboxError: If a sandbox fails.
            VerifierError: If tests/test.sh's exit code doesn't back its reward (see
                :func:`~deepgym.sandbox.check_exit`).
        """
        start = time.perf_counter()
        agent_env, verifier_env, snapshot = self.phases(dg)
        with ExitStack() as snapshots:
            if snapshot:
                agent = agent_env.run_agent_phase(dg, model_output, snapshots=snapshots)
            else:
                agent = agent_env.run_agent_phase(dg, model_output)
            if isinstance(agent, RunResult):
                return agent
            return verifier_env.grade_submission(dg, agent, start)

    def grade_submission(self, dg: DeepGym, agent: AgentRun, start: float) -> RunResult:
        """Grade the collected artifacts or resume the full VM in a fresh sandbox."""
        task = self._transfer_task(dg)
        cloud = dg.backend in ('e2b', 'modal')
        online = cloud and task.verifier_network == 'public'
        verifier_env = self
        if agent.snapshot:
            verifier_env = self.model_copy(update={'image': agent.snapshot.template})
            method = 'snapshot'
        else:
            method = 'artifacts' if task.artifacts is not None else 'workdir'
        # Opening a fresh sandbox is not the answer's time. One from the agent's snapshot is the
        # agent's own machine: there, E2B's sandbox says itself which part is E2B's.
        opening = nullcontext() if agent.snapshot else making_a_sandbox()
        try:
            with grader_setup(agent.snapshot is not None), opening:
                grader = when_free(
                    verifier_env._open,
                    dg,
                    online,
                    task.verifier_resources,
                    make_room=agent.make_room,
                )
        except ActionError as exc:
            assert agent.snapshot is not None
            result = setup_zero(exc, 'grader')
            sandbox_id = agent.snapshot.source.sandbox_id
        else:
            sandbox_id = grader.id
            try:
                result = grade(
                    grader,
                    task,
                    agent.workspace,
                    agent.workdir,
                    outputs=agent.outputs,
                    snapshot=agent.snapshot,
                )
            except OutputsNotPlacedError as exc:
                # The task did not declare them, so they may not cost the agent the grade.
                lines = (agent.artifact_diagnostics, f'Not handed over to the tests: {exc}')
                without = agent._replace(
                    outputs=b'', artifact_diagnostics='\n'.join(filter(None, lines))
                )
                return self.grade_submission(dg, without, start)
        phase_metrics = {}
        if cloud:
            phase_metrics.update(grader_network=online, grading_mode=method)
        verdict = result.verifier_result
        grade_result = build_run_result(
            verdict.model_copy(
                update={
                    'truncated': agent.timed_out,
                    'error_type': verdict.error_type
                    or ('solution_error' if agent.exit_code else None),
                    'metrics': {
                        **(verdict.metrics or {}),
                        'agent_exit_code': agent.exit_code,
                        **phase_metrics,
                    },
                }
            ),
            (time.perf_counter() - start) * 1000,
            sandbox_id,
            stderr='\n'.join(filter(None, (agent.artifact_diagnostics, result.stderr))),
            exit_code=result.exit_code,
        )
        return with_conditions(grade_result, agent.conditions)

    def _transfer_task(self, dg: DeepGym) -> HarborTask:
        """Use the work directory on both sides of a shared Modal file transfer."""
        task = self.harbor_task
        if dg.backend == 'modal' and task.shared_workdir and task.artifacts is not None:
            return task.model_copy(update={'artifacts': None})
        return task

    def _agent_environment(self, dg: DeepGym) -> HarborEnvironment:
        """Resolve the agent's prebuilt image or build its environment/ context."""
        self.check_backend(dg.backend, strict=dg.strict)
        self.check_grader_network(dg.backend)
        self.check_lifetime(dg.backend)
        return agent_image(self, dg)
