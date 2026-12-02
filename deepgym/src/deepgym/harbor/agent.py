"""The agent phase: run the model's bash script in a sandbox, then pack up its work."""

from __future__ import annotations

import math
import time
from typing import NamedTuple

from deepgym.exceptions import DeepGymError, SandboxExpiredError, TimeoutError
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


def run_agent(sandbox: Sandbox, task: HarborTask, script: str) -> AgentRun | RunResult:
    """Run *script* with bash in *task*'s work directory, then archive that directory.

    The script runs as an unprivileged user with no capabilities and no network
    (:class:`~deepgym.session.SandboxBackend`), and owns the work directory. Its processes
    are killed before the archive is made. A timeout ends the script, not the run.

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

    Raises:
        DeepGymError: If the image's WORKDIR can't be the agent's (``/``, /root, /tmp ...).
        SandboxError: If setting up the sandbox or uploading the script fails.
    """
    opened = time.monotonic()
    workdir = task.workdir or _image_workdir(sandbox, task.name)
    backend = SandboxBackend(sandbox, workdir)  # deletes the sandbox if setup fails
    try:
        sandbox.upload(script.encode('utf-8'), _SCRIPT)
        timeout = math.ceil(task.agent_timeout_sec or DEFAULT_AGENT_TIMEOUT_S)
        started = time.monotonic()
        acting_s = None
        try:
            try:
                exit_code = backend.exec(f'bash {_SCRIPT}', timeout).exit_code
            except TimeoutError:
                exit_code = None
            acting_s = time.monotonic() - started
            workspace = backend.archive_workdir()
        except SandboxExpiredError as exc:
            acting_s = time.monotonic() - started if acting_s is None else acting_s
            exhausted = ran_out_the_clock(exc, acting_s, time.monotonic() - opened)
            return failure_result(exc, sandbox.id, exhausted=exhausted)
        except Exception as exc:
            # The script has started: only a failure that is ours for certain has no verdict.
            return failure_result(exc, sandbox.id)
        return AgentRun(workspace, backend.workdir, exit_code is None, exit_code)
    finally:
        sandbox.delete()  # Never raises; a failed delete is logged, not traded for the run.


def _image_workdir(sandbox: Sandbox, name: str) -> str:
    """Return the folder exec starts in (the image's WORKDIR); delete *sandbox* if unusable.

    Raises:
        DeepGymError: If that folder can't be the agent's.
    """
    try:
        return check_workdir(sandbox.exec('pwd', timeout=30).output.strip(), HARNESS_PATHS)
    except ValueError as exc:
        sandbox.delete()
        raise DeepGymError(f'{name}: {exc}; set [environment].workdir') from exc
    except BaseException:
        sandbox.delete()
        raise
