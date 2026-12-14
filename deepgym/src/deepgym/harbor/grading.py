"""Grade a Harbor submission in a fresh sandbox.

An archive carries the declared artifacts or a legacy work directory. An E2B
snapshot carries memory and disk, so services outside the stopped agent tree
can still be running. The grader stages the original tests, clears /logs/verifier,
runs tests/test.sh as root and reads the reward with a separate command.

The harness's own commands here run with an empty environment and only root-owned
folders on PATH. tests/test.sh gets an allowlisted environment, built once before the
restore and used by the check that it can start too: the image's PATH entries that,
resolved in the grader, lie outside the work directory; HOME;
the image's locale and TERM; and the task's ``[verifier].env``. Nothing else from the
image reaches it, so no startup variable (BASH_ENV, PYTHONSTARTUP, ...) can name a file
the agent left in the work directory. The check runs in the offline network namespace
too when the task's verifier has no network, as tests/test.sh does.

Reward precedence follows Harbor: reward.json wins over reward.txt, and both must be
written during this run, since the folder is emptied first. Tests usually run the agent's
code as root; whatever that code writes while they run, including a reward file, is the
task's to guard against, as with any Harbor verifier. Tasks DeepGym exports write
reward.json last, after every solution process is gone, so theirs is always the harness's.
"""

from __future__ import annotations

import math
import shlex
from collections.abc import Iterator
from contextlib import contextmanager

from deepgym.exceptions import (
    ActionError,
    SandboxDiedError,
    SandboxError,
    SandboxExpiredError,
    TimeoutError,
    VerifierError,
    is_infrastructure_failure,
)
from deepgym.harbor.reward_file import read_reward_command, reward_result
from deepgym.harbor.snapshot import TESTS_DIR, Snapshot, reset, take_over
from deepgym.harbor.task import HARNESS_PATHS, STAGING_DIR, HarborTask, pack_files
from deepgym.models import VerifierResult
from deepgym.sandbox import (
    ExecutionResult,
    _judged_zero,
    policy_sandbox_failure,
    solution_timeout,
)
from deepgym.sandboxes import ExecResult, Sandbox
from deepgym.session import SandboxBackend, resolve_outside

REWARD_DIR = '/logs/verifier'
_TESTS_ARCHIVE = f'{STAGING_DIR}/tests.tgz'
# Image variables tests/test.sh may see, read before the restore with shell builtins.
_PASSED_ON = ('PATH', 'LANG', 'LC_ALL', 'TERM')
_IMAGE_ENV = "printf '%s\\0' " + ' '.join(f'"${{{name}-}}"' for name in _PASSED_ON)
# tests/test.sh's first line alone, uploaded here, then copied into a fresh file that mktemp
# makes from this template next to where test.sh will be (see _check_tests_start).
_FIRST_LINE = f'{STAGING_DIR}/test.sh-first-line'
_START_PROBE = f'{TESTS_DIR}/.test.sh-start-check.XXXXXX'
# Seconds the start check may run. A probe starts in 1.8 to 11 ms; only an env line with no
# program to run (env runs the file itself, over and over) or an installer launcher gets near.
_START_TIMEOUT = 60


@contextmanager
def _setup_write(backend: SandboxBackend) -> Iterator[None]:
    """Only a snapshot grader writes to the disk the agent could have filled."""
    try:
        yield
    except Exception as exc:
        if (
            not backend.from_snapshot
            or isinstance(exc, SandboxExpiredError)
            or is_infrastructure_failure(exc)
        ):
            raise
        raise ActionError(f'Failed to prepare the snapshot grader: {exc}') from exc


def _check_tests_start(
    sandbox: Sandbox,
    backend: SandboxBackend,
    task: HarborTask,
    env: dict[str, str],
    *,
    offline: bool,
) -> None:
    """Run just the interpreter line with the verifier's environment and network.

    An archive grader checks before restoring the submission. A snapshot grader
    already has the agent's filesystem, so a failure to write the probe can be
    the agent's doing. An interpreter that cannot start still invalidates the task.
    Bash handles a script without a "#!" itself and needs no probe.

    Raises:
        VerifierError: If it can't start, or never ends (env with no program to run runs
            the file itself, over and over): the task is broken.
        ActionError: If the submission prevented writing the probe on a snapshot.
    """
    first_line = task.tests['test.sh'].split(b'\n', 1)[0]
    if not first_line.startswith(b'#!'):
        return
    with _setup_write(backend):
        sandbox.upload(first_line + b'\n', _FIRST_LINE)
        # A new file mktemp makes, so the probe never replaces a task's file or follows a link.
        made = backend.exec_trusted(
            f'mkdir -p {TESTS_DIR} && probe=$(mktemp {_START_PROBE})'
            f' && cat {_FIRST_LINE} > "$probe"'
            f' && rm -f {_FIRST_LINE} && chmod +x "$probe" && echo "$probe"',
            timeout=60,
        )
        if made.exit_code:  # tests/test.sh never runs, and the grader goes with the grade
            raise SandboxError(f'Could not write the start check: {made.output}')
    probe = shlex.quote(made.output.strip())
    try:
        check = backend.exec_root(f'{probe} < /dev/null', _START_TIMEOUT, offline=offline, env=env)
    except TimeoutError as exc:
        raise VerifierError(
            f'{TESTS_DIR}/test.sh can not start: its "#!" line did not end within '
            f'{_START_TIMEOUT} s'
        ) from exc
    finally:
        backend.exec_trusted(f'rm -f {probe}', timeout=60)  # also ends a loop of execs
    if check.exit_code:
        why = check.output.strip() or f'its "#!" program is missing or failed ({check.exit_code})'
        raise VerifierError(f'{TESTS_DIR}/test.sh can not start: {why}')


def grade(
    sandbox: Sandbox,
    task: HarborTask,
    workspace: bytes,
    workdir: str,
    *,
    snapshot: Snapshot | None = None,
) -> ExecutionResult:
    """Run *task*'s tests against the submitted archive or restored filesystem.

    Args:
        sandbox: A fresh verifier sandbox, deleted after grading.
        task: The task whose tests/test.sh grades.
        workspace: The archive to restore, empty for a snapshot.
        snapshot: The stopped session and its full VM snapshot, when applicable.
        workdir: The agent's resolved working directory, used to locate its outputs.

    Returns:
        The reward as a verifier result, the tests' whole output, and their exit code; a
        judged 0 for whatever stops the tests or their reward once they started (see
        :func:`_run_tests`).

    Raises:
        SandboxError: If setting up the sandbox fails.
        VerifierError: If tests/test.sh can't start on the clean grader: the task is broken.
    """
    try:
        artifacts = task.resolved_artifacts(workdir)
        if snapshot:
            backend = snapshot.grader(sandbox)
    except BaseException:
        sandbox.delete()
        raise
    if not snapshot:
        backend = SandboxBackend(
            sandbox,
            task.verifier_workdir or workdir,
            allow_tmp=task.artifacts is not None,
            own_workdir=artifacts is None,
            reserved=HARNESS_PATHS,
        )
    try:
        image_env = sandbox.exec(_IMAGE_ENV, timeout=30)
        if image_env.exit_code:
            raise SandboxError(f'Could not read the grader environment: {image_env.output}')
        image = dict(zip(_PASSED_ON, image_env.output.split('\0'), strict=False))
        dedicated = bool(task.verifier_docker_image or task.verifier_dockerfile)
        if snapshot:
            with _setup_write(backend):
                reset(backend, image)
        if dedicated:
            # Only the verifier image is present while we overlay its private tests.
            _stage_tests(sandbox, backend, task, preserve_baked=True)
        # The start check and tests/test.sh use the same environment.
        env = _test_env(backend, task, image, workdir, *(source for source, _ in artifacts or ()))
        offline = task.verifier_network == 'no-network'
        _check_tests_start(sandbox, backend, task, env, offline=offline)
        if snapshot:
            take_over(backend)
        else:
            backend.restore_workdir(workspace, artifacts=artifacts, artifact_workdir=workdir)
        if not dedicated:
            _stage_tests(sandbox, backend, task, preserve_baked=False)
        return _run_tests(backend, task, env, offline=offline)
    except ActionError as exc:
        return _judged_zero(str(exc), 'policy_sandbox_failure')
    finally:
        sandbox.delete()  # Never raises; a failed delete is logged, not traded for the grade.


def _run_tests(
    backend: SandboxBackend, task: HarborTask, env: dict[str, str], *, offline: bool
) -> ExecutionResult:
    """Run tests/test.sh on the restored submission, offline if *offline*, and read its reward.

    Empty the reward folder so only what test.sh writes counts. A snapshot can
    already have a full disk. Once the test starts on the submission, whose code it
    may run as root, what stops it or its reward is the agent's 0: a timeout, a sandbox
    that died, an exit but 0, 1 and 2 (a test.sh that can no longer start included, see
    :func:`_check_tests_start`), or a reward that is missing, can't be read or isn't a
    score.

    Raises:
        SandboxError: If the reward folder can't be emptied, or the provider fails.
    """
    with _setup_write(backend):
        cleared = backend.exec_trusted(f'rm -rf {REWARD_DIR} && mkdir -p {REWARD_DIR}', timeout=60)
        if cleared.exit_code != 0:
            raise SandboxError(f'Could not empty {REWARD_DIR}: {cleared.output}')
    timeout = math.ceil(task.verifier_timeout_sec)
    try:
        tests = backend.exec_root(f'{TESTS_DIR}/test.sh', timeout, offline=offline, env=env)
    except TimeoutError:
        return solution_timeout(timeout)
    except SandboxDiedError as exc:  # its code can kill the sandbox (kill -9 1, as root)
        return policy_sandbox_failure(exc)
    if tests.exit_code not in (0, 1, 2):
        # The agent's code can end it so (pytest exits 3 to 5 on an internal error, a usage
        # error or no tests), whatever reward it wrote, or that end would dodge the score.
        return _no_reward(f'tests/test.sh ended with exit {tests.exit_code}', tests)
    unreadable = 'the reward tests/test.sh left could not be read'
    try:
        listing = backend.exec_trusted(read_reward_command(REWARD_DIR), timeout=60)
    except (TimeoutError, SandboxDiedError) as exc:  # what it left there (a huge file, say)
        return _no_reward(f'{unreadable}: {exc}', tests)
    if listing.exit_code != 0:
        return _no_reward(f'{unreadable}: {listing.output}', tests)
    if listing.output.strip() == 'none':
        # A missing reward is a judged failure even when the external test script itself
        # used the reserved exit code 2.
        return _no_reward('tests/test.sh finished without writing a reward', tests)
    try:
        verdict = reward_result(listing.output, tests)
    except VerifierError as exc:  # an InvalidScoreError too
        # So is a reward that can't be read or isn't a score: the agent's code can make
        # the tests write one (a crash that turns passed/total into a division by zero).
        return _no_reward(f'tests/test.sh wrote no usable reward: {exc}', tests)
    return ExecutionResult(verdict, stderr=tests.output, exit_code=tests.exit_code)


def _no_reward(details: str, tests: ExecResult) -> ExecutionResult:
    """Return the judged 0 of *tests* that ran on the agent's submission and left no reward
    to use: none, one that can't be read or isn't a score, or an abnormal end."""
    return ExecutionResult(
        VerifierResult(
            score=0.0,
            passed=False,
            error_type='policy_sandbox_failure',
            details=details,
            metrics={'tests_exit_code': tests.exit_code},
        ),
        stderr=tests.output,
        exit_code=1,
    )


def _stage_tests(
    sandbox: Sandbox, backend: SandboxBackend, task: HarborTask, *, preserve_baked: bool
) -> None:
    archive = pack_files(task.tests)
    with _setup_write(backend):
        sandbox.upload(archive, _TESTS_ARCHIVE)
        clean = f'test ! -L {TESTS_DIR}' if preserve_baked else f'rm -rf {TESTS_DIR}'
        staged = backend.exec_trusted(
            f'{clean} && mkdir -p {TESTS_DIR} && '
            f'tar -xzf {_TESTS_ARCHIVE} -C {TESTS_DIR} && rm -f {_TESTS_ARCHIVE} && '
            f'chmod +x {TESTS_DIR}/test.sh',
            timeout=120,
        )
        if staged.exit_code != 0:
            raise SandboxError(f'Failed to stage the tests: {staged.output}')


def _test_env(
    backend: SandboxBackend, task: HarborTask, image: dict[str, str], *submitted: str
) -> dict[str, str]:
    """The only variables tests/test.sh gets (see the module docstring)."""
    basics = {name: value for name, value in image.items() if value and name != 'PATH'}
    return {
        **basics,
        'HOME': '/root',
        **task.verifier_env,
        'PATH': resolve_outside(backend, image.get('PATH', ''), *submitted),
    }
