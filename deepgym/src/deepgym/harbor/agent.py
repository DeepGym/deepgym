"""The agent phase: run the model's bash script in a sandbox, then pack up its work."""

from __future__ import annotations

import math
import shlex
import time
from collections.abc import Callable
from contextlib import ExitStack
from typing import NamedTuple

from deepgym.answer_clock import answer_graded
from deepgym.exceptions import DeepGymError, SandboxError, TimeoutError
from deepgym.harbor.collect import run_hooks
from deepgym.harbor.grading import check_snapshot_start
from deepgym.harbor.outcomes import failure_metrics, with_conditions
from deepgym.harbor.output_folder import collect_undeclared, make_folder
from deepgym.harbor.snapshot import Snapshot, check_snapshot_workdir
from deepgym.harbor.task import HARNESS_PATHS, STAGING_DIR, HarborTask
from deepgym.image_python import ImagePython
from deepgym.models import HarborConditions, RunResult
from deepgym.sandboxes import Sandbox
from deepgym.sandboxes.image_steps import setup_failure
from deepgym.session import (
    OUTPUT_DIR,
    SandboxBackend,
    check_workdir,
    failure_result,
    ran_out_the_clock,
)

ISOLATED = HarborConditions(agent_user='dgagent', agent_network=False, process_context='isolated')

DEFAULT_AGENT_TIMEOUT_S = 1800
"""Seconds the agent's script may run when task.toml sets no ``[agent].timeout_sec``."""

# Root-owned and readable, outside the work directory so it isn't graded.
_SCRIPT = f'{STAGING_DIR}/agent.sh'


class AgentRun(NamedTuple):
    """What the agent left behind."""

    workspace: bytes
    """The work directory as a gzipped tar."""

    workdir: str
    """Where the work directory is."""

    timed_out: bool
    """Whether the script was killed at the agent timeout."""

    exit_code: int | None
    """The solve script's exit status, or None when its timeout interrupted it."""

    artifact_diagnostics: str = ''
    """Each collect hook that failed, what there was of each output, and why one was not handed
    over."""

    conditions: HarborConditions = ISOLATED

    snapshot: Snapshot | None = None
    """A temporary E2B snapshot and its stopped session, in place of the archive."""

    output: str = ''
    """What the script printed, stdout and stderr together; empty when its timeout stopped it."""

    outputs: bytes = b''
    """What it left in Harbor's folder for outputs, as a gzipped tar; empty for nothing, for a
    snapshot, or when the task declares that folder itself."""

    make_room: Callable[[], object] = lambda: None
    """Deletes its sandbox if that still stands, for a grader that has to wait for a place."""


def agent_backend(
    sandbox: Sandbox,
    task: HarborTask,
    conditions: HarborConditions,
    *,
    isolate_processes: bool,
    packs: bool = False,
) -> SandboxBackend:
    """Prepare the task's work directory and execution user for either agent path. With *packs*,
    what the agent runs needs tar and gzip itself."""
    has_manifest = task.artifacts is not None
    workdir = task.workdir or _image_workdir(sandbox, task.name, allow_tmp=has_manifest)
    backend = SandboxBackend(
        sandbox,
        workdir,
        allow_tmp=has_manifest,
        reserved=HARNESS_PATHS,
        isolate_processes=isolate_processes,
        public_network=conditions.agent_network,
        vm_user=conditions.agent_user if conditions.process_context == 'vm' else None,
        # A grader with this image unpacks the tests in it. For one of its own, Python packs here.
        packs=packs or not task.has_own_grader,
        by_path=task.takes_from(workdir),
        needs=ImagePython.for_harbor(task, workdir, conditions),
    )
    try:
        backend.output_dir = make_folder(backend, task.name)
        if conditions.snapshot_mode:
            check_snapshot_start(sandbox, backend, task)
    except BaseException:
        backend.close()
        raise
    return backend


def collect_submission(
    backend: SandboxBackend,
    artifacts: tuple[tuple[str, tuple[str, ...]], ...] | None,
    exit_code: int | None,
    conditions: HarborConditions,
    snapshots: ExitStack | None,
    diagnostics: list[str],
) -> AgentRun:
    """Collect the declared transfer or snapshot the stopped agent for a fresh grader. What there
    was of each output joins *diagnostics*."""
    snapshot = None
    outputs = b''
    if snapshots is None:
        workspace = backend.archive_workdir(artifacts=artifacts, diagnostics=diagnostics)
        declared = [source for source, _ in artifacts or ()]
        if OUTPUT_DIR not in declared:
            outputs = collect_undeclared(backend, declared, diagnostics)
    else:
        if not backend.agent_stopped:
            raise DeepGymError('Cannot snapshot an active agent')
        snapshot = Snapshot.capture(backend, snapshots)
        workspace = b''
    return AgentRun(
        workspace,
        backend.workdir,
        exit_code is None,
        exit_code,
        '\n'.join(diagnostics),
        conditions,
        snapshot,
        outputs=outputs,
    )


def run_agent(
    sandbox: Sandbox,
    task: HarborTask,
    script: str,
    *,
    prepare_solution: bool = False,
    conditions: HarborConditions = ISOLATED,
    isolate_processes: bool = False,
    snapshots: ExitStack | None = None,
) -> AgentRun | RunResult:
    """Run *script* in the agent workdir, then collect the task's declared outputs.

    An isolated agent runs offline under an unprivileged account. A VM agent
    uses the requested account; a root one can leave services running into grading,
    while a snapshot grader stops every process of any other account first.
    A timeout ends the script; grading still runs on what the script produced.

    Returns:
        What the agent left behind; or, once its script has started, the result of any
        failure (see :func:`~deepgym.session.failure_result`): no verdict only if it is ours
        for certain (or the provider's lifetime ran out before the script took half the
        time), else the agent's judged 0 (its sandbox died, its work directory can't be
        packed or read back, ...).

    Args:
        sandbox: A fresh sandbox from the task's image; deleted afterwards.
        task: The task; its workdir, else the image's WORKDIR, is the work directory.
        script: The model's output.
        prepare_solution: Give a recognized reference replay an empty private /solution.
        conditions: User, network and process context for the agent.
        isolate_processes: Require a dedicated PID namespace also for archive grading.
        snapshots: Keep the final filesystem for this run's E2B grader.

    Raises:
        DeepGymError: If the task requests an unsafe workdir or a whole-/tmp archive.
        SandboxError: If setting up the sandbox or uploading the script fails.
    """
    opened = time.monotonic()
    backend = agent_backend(
        sandbox,
        task,
        conditions,
        isolate_processes=isolate_processes or snapshots is not None,
        packs=prepare_solution,
    )
    if not backend.vm_context and not backend._agent_namespace:
        conditions = conditions.model_copy(update={'process_context': 'sandbox'})
    try:
        if prepare_solution:
            owner = shlex.quote(conditions.agent_user.partition(':')[0])
            setup = backend.exec_trusted(
                f'rm -rf /solution && install -d -m 700 -o {owner} /solution',
                60,
            )
            if setup.exit_code:
                raise DeepGymError(f'Could not prepare the reference directory: {setup.output}')
        artifacts = task.resolved_artifacts(backend.workdir)
        sandbox.upload(script.encode('utf-8'), _SCRIPT)
        timeout = math.ceil(task.agent_timeout_sec or DEFAULT_AGENT_TIMEOUT_S)
        started = time.monotonic()
        acting_s = None
        phase = 'agent'
        diagnostics = [backend.remark] if backend.remark else []
        backend.policy_next()
        try:
            try:
                ran = backend.exec(f'bash {_SCRIPT}', timeout, offline=not conditions.agent_network)
                exit_code, output = ran.exit_code, ran.output
            except TimeoutError:
                exit_code, output = None, ''
            acting_s = time.monotonic() - started
            phase = 'collect'
            run_hooks(backend, task, conditions, diagnostics)
            phase = 'agent'
            if isolate_processes or snapshots is not None or conditions.process_context == 'vm':
                backend.stop_agent()
            phase = 'snapshot' if snapshots is not None else 'archive'
            if snapshots is not None:
                check_snapshot_workdir(backend)
            submission = collect_submission(
                backend, artifacts, exit_code, conditions, snapshots, diagnostics
            )
            return submission._replace(output=output)
        except Exception as exc:
            if acting_s is None:
                acting_s = time.monotonic() - started
            exhausted = ran_out_the_clock(exc, acting_s, time.monotonic() - opened)
            result = failure_result(exc, sandbox.id, exhausted=exhausted)
            result.metrics = failure_metrics(phase, exc)
            result.stderr = '\n'.join(filter(None, (*diagnostics, result.stderr)))
            return answer_graded(with_conditions(result, conditions))
    finally:
        sandbox.delete()  # Never raises; a failed delete is logged, not traded for the run.


def _image_workdir(sandbox: Sandbox, name: str, *, allow_tmp: bool = False) -> str:
    """Return the folder exec starts in (the image's WORKDIR); delete *sandbox* if unusable.

    Raises:
        DeepGymError: If that folder can't be the agent's.
        SandboxError: If the image can't run a command.
    """
    try:
        found = sandbox.exec('pwd', timeout=30)
        if found.exit_code != 0:
            raise SandboxError(f'{name}: {setup_failure(found.output)}')
        folder = found.output.partition('\n')[0]  # a warning of the shell's comes after it
        return check_workdir(folder, HARNESS_PATHS, allow_tmp=allow_tmp)
    except ValueError as exc:
        sandbox.delete()
        raise DeepGymError(f'{name}: {exc}; set [environment].workdir') from exc
    except BaseException:
        sandbox.delete()
        raise
