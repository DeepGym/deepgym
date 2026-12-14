"""Transfer a stopped Harbor agent's full E2B VM into a fresh grader."""

import copy
import shlex
from contextlib import ExitStack
from typing import NamedTuple

from deepgym.exceptions import DeepGymError, SandboxError
from deepgym.harbor.task import STAGING_DIR, HarborTask
from deepgym.sandboxes import TRUSTED_PATH, Sandbox
from deepgym.session import SandboxBackend, _take_over

TESTS_DIR = '/tests'


def use_snapshot(provider: str, task: HarborTask, same_image: bool) -> bool:
    """Only shared E2B environments without declared output paths resume the VM."""
    return (
        provider == 'e2b'
        and not task.artifacts
        and task.verifier_environment_mode != 'separate'
        and same_image
    )


def check_snapshot_workdir(backend: SandboxBackend) -> None:
    """Check the original path both before capture and after restore."""
    resolved = backend.exec_trusted(f'realpath -- {shlex.quote(backend.workdir)}', 60)
    if resolved.exit_code or resolved.output.strip() != backend.workdir:
        raise SandboxError('The work directory moved before grading')


class Snapshot(NamedTuple):
    """A temporary build and the accounts and namespaces it carries."""

    template: str
    source: SandboxBackend

    @classmethod
    def capture(cls, backend: SandboxBackend, stack: ExitStack) -> 'Snapshot':
        """Own the snapshot until the grader and its sandbox are finished."""
        from deepgym.sandboxes.e2b import E2BSandbox

        sandbox = backend._sandbox
        if not isinstance(sandbox, E2BSandbox):
            raise DeepGymError('Full VM grading needs an E2B sandbox')
        return cls(stack.enter_context(sandbox.snapshot()), backend)

    def grader(self, sandbox: Sandbox) -> SandboxBackend:
        """Bind the restored session to its new sandbox and check it before uploads."""
        grader = copy.copy(self.source)
        grader._sandbox = sandbox
        grader.from_snapshot = True
        grader.sandbox_id = sandbox.id
        grader.sandbox_lifetime_s = sandbox.lifetime_s
        grader._check_path()
        check_snapshot_workdir(grader)
        return grader


def reset(backend: SandboxBackend, image: dict[str, str]) -> None:
    """Use the sealed system PATH and discard the previous tests and staging files."""
    image['PATH'] = TRUSTED_PATH
    cleaned = backend.exec_trusted(
        f'rm -rf {TESTS_DIR} /solution {STAGING_DIR} && mkdir {TESTS_DIR}', 60
    )
    if cleaned.exit_code:
        raise SandboxError(f'Could not reset the snapshot grader: {cleaned.output}')


def take_over(backend: SandboxBackend) -> None:
    """Match archive ownership, except for shared /tmp."""
    if backend.workdir != '/tmp':
        backend._finish_restore(_take_over(shlex.quote(backend.workdir)), backend.workdir)
