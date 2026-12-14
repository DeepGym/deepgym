"""A Harbor task as a single-turn DeepGym environment."""

from __future__ import annotations

import base64
import math
import os
import time
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING

from deepgym.exceptions import DeepGymError
from deepgym.harbor.agent import AgentRun, run_agent
from deepgym.harbor.grading import grade
from deepgym.harbor.snapshot import use_snapshot
from deepgym.harbor.task import HarborTask, pack_files
from deepgym.models import Environment, RunResult
from deepgym.sandbox import build_run_result
from deepgym.sandboxes import Sandbox, build_image, open_sandbox
from deepgym.sandboxes.protocol import E2B_SNAPSHOT_MODE, SandboxResources

if TYPE_CHECKING:
    from deepgym.core import DeepGym

_REFERENCE_HEADER = 'solution=/solution\n'


class HarborEnvironment(Environment):
    """One Harbor task: the model output is a bash script, and tests/test.sh scores it.

    With a sandbox backend, ``dg.run(env, script)`` runs the script as an unprivileged,
    normally offline user in the task's image (:func:`~deepgym.harbor.agent.run_agent`),
    then grades its submitted work in a fresh sandbox from the verifier's image, or the
    agent image when no verifier image is supplied (:func:`~deepgym.harbor.grading.grade`).
    Local mode has no sandbox, so it refuses.

    Example:
        >>> env = HarborEnvironment.from_dir(Path('tasks/hello-world'))
        >>> DeepGym(mode='docker').run(env, 'echo hello > /app/hello.txt').score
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
        """Read the task folder at *path* and wrap it.

        Raises:
            ValueError: If the folder isn't a valid Harbor task.
        """
        return cls.from_task(HarborTask.from_dir(path))

    @property
    def reference_solution(self) -> str | None:
        """A reference script that unpacks solution/ at Harbor's absolute solution path."""
        if not self.harbor_task.solution:
            return None
        archive = base64.b64encode(pack_files(self.harbor_task.solution)).decode('ascii')
        return (
            _REFERENCE_HEADER
            + f'echo \'{archive}\' | base64 -d | tar -xzf - -C "$solution" || exit 1\n'
            'bash "$solution/solve.sh"\n'
        )

    def run_agent_phase(
        self, dg: DeepGym, script: str, *, snapshots: ExitStack | None = None
    ) -> AgentRun | RunResult:
        """Run only the agent phase, returning its archived submission for QA or grading."""
        env = self._agent_environment(dg)
        reference = self.reference_solution if script.startswith(_REFERENCE_HEADER) else None
        online = (
            dg.backend in ('e2b', 'modal')
            and self.harbor_task.agent_allow_internet
            and os.getenv('DEEPGYM_HARBOR_AGENT_INTERNET') == '1'
        )
        return run_agent(
            env._open(dg, online, self.harbor_task.resources),
            self.harbor_task,
            script,
            internet=online,
            snapshots=snapshots,
            prepare_solution=reference is not None and script.startswith(reference),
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
            SandboxError: In local mode, or if a sandbox fails.
            VerifierError: If tests/test.sh's exit code doesn't back its reward (see
                :func:`~deepgym.sandbox.check_exit`).
        """
        start = time.perf_counter()
        agent_env = self._agent_environment(dg)
        verifier_env = agent_env._verifier_environment(dg)
        task = self.harbor_task
        with ExitStack() as snapshots:
            if use_snapshot(dg.backend, task, verifier_env is agent_env):
                agent = agent_env.run_agent_phase(dg, model_output, snapshots=snapshots)
            else:
                agent = agent_env.run_agent_phase(dg, model_output)
            if isinstance(agent, RunResult):
                return agent
            return verifier_env.grade_submission(dg, agent, start)

    def grade_submission(self, dg: DeepGym, agent: AgentRun, start: float) -> RunResult:
        """Grade the collected artifacts or resume the full VM in a fresh sandbox."""
        task = self.harbor_task
        cloud = dg.backend in ('e2b', 'modal')
        online = cloud and task.verifier_network_declared and task.verifier_network == 'public'
        verifier_env = self
        if agent.snapshot:
            verifier_env = self.model_copy(update={'image': agent.snapshot.template})
            method = 'snapshot'
        else:
            method = 'artifacts' if task.artifacts is not None else 'workdir'
        grader = verifier_env._open(dg, online, task.verifier_resources)
        result = grade(grader, task, agent.workspace, agent.workdir, snapshot=agent.snapshot)
        phase_metrics = (
            {'agent_network': agent.network, 'grader_network': online, 'grading_mode': method}
            if cloud
            else {}
        )
        if agent.snapshot:
            phase_metrics['snapshot_mode'] = E2B_SNAPSHOT_MODE
        verdict = result.verifier_result
        return build_run_result(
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
            grader.id,
            stderr='\n'.join(filter(None, (agent.artifact_diagnostics, result.stderr))),
            exit_code=result.exit_code,
        )

    def _agent_environment(self, dg: DeepGym) -> HarborEnvironment:
        """Resolve the agent's prebuilt image or build its environment/ context."""
        if self.image:
            image = self._prebuilt(dg, self.image, self.harbor_task.resources)
            return self if image == self.image else self.model_copy(update={'image': image})
        task = self.harbor_task
        if task.dockerfile is None:
            raise DeepGymError(
                f'{self.name} has neither [environment].docker_image nor environment/Dockerfile'
            )
        try:
            image = build_image(dg.backend, task.build_context, resources=task.resources)
        except ValueError as exc:
            raise DeepGymError(f'{self.name}: {exc}') from exc
        return self.model_copy(update={'image': image})

    @staticmethod
    def _prebuilt(dg: DeepGym, image: str, resources: SandboxResources) -> str:
        """Resolve a Harbor registry image on E2B. Bare template ids still work."""
        if dg.backend == 'e2b' and ('/' in image or ':' in image):
            from deepgym.sandboxes.e2b.images import image_template

            return image_template(image, resources)
        return image

    def _verifier_environment(self, dg: DeepGym) -> HarborEnvironment:
        """Choose the verifier sandbox before running the agent."""
        task = self.harbor_task
        image = task.verifier_docker_image
        if image is None:
            if task.verifier_dockerfile is None:
                if 'Dockerfile' in task.tests and task.verifier_environment_mode != 'shared':
                    raise DeepGymError(f'{self.name}: the verifier tests/Dockerfile is unavailable')
                if dg.backend != 'e2b' or task.verifier_resources == task.resources:
                    return self
                # Same source, different allocation. The E2B build fixes its size.
                if task.docker_image:
                    image = self._prebuilt(dg, task.docker_image, task.verifier_resources)
                else:
                    image = build_image(
                        dg.backend, task.build_context, resources=task.verifier_resources
                    )
                return self.model_copy(update={'image': image, 'snapshot': None})
            try:
                image = build_image(
                    dg.backend, task.verifier_build_context, resources=task.verifier_resources
                )
            except ValueError as exc:
                raise DeepGymError(f'{self.name}: {exc}') from exc
        else:
            image = self._prebuilt(dg, image, task.verifier_resources)
        # Daytona gives a snapshot precedence over the image.
        return self.model_copy(update={'image': image, 'snapshot': None})
