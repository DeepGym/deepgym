"""The agent phase: run the model's bash script in a sandbox, then pack up its work."""

from __future__ import annotations

import math
import time
from contextlib import ExitStack
from typing import NamedTuple

from deepgym.exceptions import DeepGymError, SandboxExpiredError, TimeoutError
from deepgym.harbor.snapshot import Snapshot, check_snapshot_workdir
from deepgym.harbor.task import HARNESS_PATHS, STAGING_DIR, HarborTask
from deepgym.models import RunResult
from deepgym.sandboxes import Sandbox
from deepgym.session import SandboxBackend, check_workdir, failure_result, ran_out_the_clock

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
    """Messages about declared outputs omitted during collection."""

    network: bool = False
    """Whether the script ran with public internet access."""

    snapshot: Snapshot | None = None
    """A temporary E2B snapshot and its stopped session, in place of the archive."""


def run_agent(
    sandbox: Sandbox,
    task: HarborTask,
    script: str,
    *,
    prepare_solution: bool = False,
    internet: bool = False,
    snapshots: ExitStack | None = None,
) -> AgentRun | RunResult:
    """Run *script* in the agent workdir, then collect the task's declared outputs.

    The script runs as an unprivileged user with no capabilities and by default no network
    (:class:`~deepgym.session.SandboxBackend`). It owns an ordinary workdir. If the
    task declares artifacts, it can instead work in shared /tmp with normal user rights.
    Its processes are killed before collection or a snapshot. An archive holds the
    whole workdir by default.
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
        internet: Run the script outside the offline namespace for an opted-in task.
        snapshots: Keep the final filesystem for this run's E2B grader.

    Raises:
        DeepGymError: If the task requests an unsafe workdir or a whole-/tmp archive.
        SandboxError: If setting up the sandbox or uploading the script fails.
    """
    opened = time.monotonic()
    has_manifest = task.artifacts is not None
    workdir = task.workdir or _image_workdir(sandbox, task.name, allow_tmp=has_manifest)
    backend = SandboxBackend(
        sandbox,
        workdir,
        allow_tmp=has_manifest,
        reserved=HARNESS_PATHS,
        isolate_processes=snapshots is not None,
    )
    try:
        if prepare_solution:
            setup = backend.exec_trusted(
                'rm -rf /solution && install -d -m 700 -o dgagent /solution', 60
            )
            if setup.exit_code:
                raise DeepGymError(f'Could not prepare the reference directory: {setup.output}')
        artifacts = task.resolved_artifacts(backend.workdir)
        sandbox.upload(script.encode('utf-8'), _SCRIPT)
        timeout = math.ceil(task.agent_timeout_sec or DEFAULT_AGENT_TIMEOUT_S)
        started = time.monotonic()
        acting_s = None
        try:
            try:
                exit_code = backend.exec(f'bash {_SCRIPT}', timeout, offline=not internet).exit_code
            except TimeoutError:
                exit_code = None
            acting_s = time.monotonic() - started
            diagnostics: list[str] = []
            if snapshots is None:
                workspace = backend.archive_workdir(artifacts=artifacts, diagnostics=diagnostics)
            else:
                backend.stop_agent()
                check_snapshot_workdir(backend)
                workspace = b''
        except SandboxExpiredError as exc:
            acting_s = time.monotonic() - started if acting_s is None else acting_s
            exhausted = ran_out_the_clock(exc, acting_s, time.monotonic() - opened)
            result = failure_result(exc, sandbox.id, exhausted=exhausted)
        except Exception as exc:
            # The script has started: only a failure that is ours for certain has no verdict.
            result = failure_result(exc, sandbox.id)
        else:
            snapshot = Snapshot.capture(backend, snapshots) if snapshots is not None else None
            return AgentRun(
                workspace,
                backend.workdir,
                exit_code is None,
                exit_code,
                '\n'.join(diagnostics),
                internet,
                snapshot,
            )
        return result.model_copy(
            update={'metrics': {**(result.metrics or {}), 'agent_network': internet}}
        )
    finally:
        sandbox.delete()  # Never raises; a failed delete is logged, not traded for the run.


def _image_workdir(sandbox: Sandbox, name: str, *, allow_tmp: bool = False) -> str:
    """Return the folder exec starts in (the image's WORKDIR); delete *sandbox* if unusable.

    Raises:
        DeepGymError: If that folder can't be the agent's.
    """
    try:
        return check_workdir(
            sandbox.exec('pwd', timeout=30).output.strip(), HARNESS_PATHS, allow_tmp=allow_tmp
        )
    except ValueError as exc:
        sandbox.delete()
        raise DeepGymError(f'{name}: {exc}; set [environment].workdir') from exc
    except BaseException:
        sandbox.delete()
        raise
