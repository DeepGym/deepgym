"""Transfer a stopped Harbor agent's full E2B VM into a fresh grader."""

import copy
import shlex
from contextlib import ExitStack
from typing import NamedTuple

from deepgym.exceptions import DeepGymError, SandboxError
from deepgym.harbor.task import HARNESS_PATHS, STAGING_DIR, HarborTask
from deepgym.sandboxes import TRUSTED_PATH, Sandbox
from deepgym.session import OUTPUT_DIR, SandboxBackend, _standalone, _take_over

TESTS_DIR = '/tests'


def use_snapshot(provider: str, task: HarborTask, same_image: bool) -> bool:
    """Only shared E2B environments without declared output paths resume the VM."""
    return provider == 'e2b' and task.shared_workdir and same_image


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
        """Bind the restored session to its new sandbox for the grader's setup checks."""
        grader = copy.copy(self.source)
        grader._sandbox = sandbox
        grader.from_snapshot = True
        grader.sandbox_id = sandbox.id
        grader.sandbox_lifetime_s = sandbox.lifetime_s
        return grader


def path_for_tests(backend: SandboxBackend) -> str:
    """The image's PATH for the tests, as it was before the agent started: the folders where nobody
    but root can change a program, or all of them if the agent is root."""
    path = [folder for folder in backend._image.get('PATH', '').split(':') if folder[:1] == '/']
    if path and backend._agent_uid:
        path = backend.only_roots(path)
    return ':'.join(path) or TRUSTED_PATH


def reset(backend: SandboxBackend) -> None:
    """Discard the previous tests and staging files, and make a new staging folder that only root
    can enter."""
    cleaned = backend.exec_trusted(
        f'rm -rf {TESTS_DIR} /solution {STAGING_DIR} && mkdir {TESTS_DIR} && '
        f'mkdir -m 700 {STAGING_DIR}',
        60,
    )
    if cleaned.exit_code:
        raise SandboxError(f'Could not reset the snapshot grader: {cleaned.output}')


def take_over(backend: SandboxBackend) -> None:
    """Match archive ownership, except for shared /tmp, then refuse a link there that the
    tests must not follow (see :mod:`deepgym.harbor.workdir_links`). The same holds for Harbor's
    folder for outputs, which the tests read too, unless the agent removed it. A link there may
    lead into the work directory."""
    workdir, folder = backend.workdir, shlex.quote(backend.output_dir)
    owned = '' if workdir == '/tmp' else f'{_take_over(shlex.quote(workdir))} && '
    links, output_links = (
        _standalone('harbor/workdir_links.py', path, workdir, *HARNESS_PATHS)
        for path in (workdir, backend.output_dir)
    )
    backend._finish_restore(
        f'{owned}{links} && if [ -e {OUTPUT_DIR} ] || [ -L {OUTPUT_DIR} ]; then '
        f'[ "$(realpath {OUTPUT_DIR} 2>/dev/null)" = {folder} ] || '
        f'{{ echo "{OUTPUT_DIR} was moved or replaced by a link"; exit 1; }}; '
        f'{_take_over(folder)} && {output_links}; fi',
        f'{workdir} and {OUTPUT_DIR}',
    )
