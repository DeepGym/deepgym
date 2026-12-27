"""Harbor's folder for what an agent hands in, ``/logs/artifacts``: every task has it, declared
or not. It is made for the agent's user before the agent starts. What the agent left there is
archived beside the declared outputs, and a grader on a clean machine gets it back. A grader that
resumes the agent's machine checks the folder as it does the work directory (see
:func:`~deepgym.harbor.snapshot.take_over`).

A task that did not declare the folder did not ask for it, so nothing that happens to it on the
way costs the agent points.
"""

from __future__ import annotations

from deepgym.exceptions import DeepGymError, SandboxError, is_infrastructure_failure
from deepgym.harbor.task import HARNESS_PATHS
from deepgym.session import OUTPUT_DIR, SandboxBackend, check_workdir

_FOLDER = ((OUTPUT_DIR, ()),)


class OutputsNotPlacedError(DeepGymError):
    """What the agent left in Harbor's folder for outputs can't be put in place."""


def make_folder(backend: SandboxBackend, task: str) -> str:
    """Make Harbor's folder for outputs, which every task has there, for the agent's user: /logs
    stays root's, so an agent that is not root could not. Return where it really is.

    Raises:
        DeepGymError: If the image has a link there that leads to a folder the agent can't have.
        SandboxError: If it can't be made.
    """
    owner = f'chown {backend._agent_uid} {OUTPUT_DIR} && chmod 755 {OUTPUT_DIR}'
    made = backend.exec_trusted(
        f'mkdir -p {OUTPUT_DIR} && {owner} && realpath {OUTPUT_DIR}', timeout=60
    )
    if made.exit_code:
        raise SandboxError(f'Could not make {OUTPUT_DIR}: {made.output}')
    real = made.output.strip() or OUTPUT_DIR
    try:
        return check_workdir(real, HARNESS_PATHS, output=True)
    except ValueError as exc:
        raise DeepGymError(f'{task}: {OUTPUT_DIR} leads to {real!r} in the image: {exc}') from exc


def collect_undeclared(
    backend: SandboxBackend, declared: list[str], diagnostics: list[str]
) -> bytes:
    """Archive what is in Harbor's folder for outputs, which its verifiers get from every task,
    but nothing that is *declared* there: that went over already, by the task's own rules.

    The task did not ask for it, so a folder that can't be handed over, too large for instance,
    costs the agent nothing: the run goes on without it, and says so.

    Raises:
        Exception: If the provider failed. The answer may lie there, so nothing is graded.
    """
    try:
        held = backend.exec_trusted(f'ls -A {OUTPUT_DIR} 2>/dev/null | wc -l', timeout=60)
        if held.output.strip() in ('', '0'):
            return b''
        return backend.archive_workdir(artifacts=_FOLDER, apart=declared, diagnostics=diagnostics)
    except Exception as exc:  # some providers' clients raise their own
        if is_infrastructure_failure(exc):
            raise
        diagnostics.append(f'Not handed over to the tests: {exc}')
        return b''


def place_undeclared(backend: SandboxBackend, outputs: bytes, workdir: str) -> None:
    """Put Harbor's folder for outputs in place, which the task did not declare.

    Raises:
        OutputsNotPlacedError: If it does not fit, takes too long or is in the way of the image's
            files. The sandbox may be full or gone: grade without the folder, in a new one.
        SandboxError: If the provider failed. The answer may lie there, so nothing is graded.
    """
    try:
        backend.restore_workdir(outputs, artifacts=_FOLDER, artifact_workdir=workdir)
    except Exception as exc:  # some providers' clients raise their own
        if is_infrastructure_failure(exc):
            raise SandboxError(f'Could not hand over {OUTPUT_DIR}: {exc}') from exc
        raise OutputsNotPlacedError(str(exc)) from exc
