"""Grade an agent's work directory in a fresh sandbox the agent never touched.

The agent hands over the declared artifacts, or its work directory for a legacy task.
The grader boots a fresh sandbox, stages the task's tests alongside any baked verifier
files, empties /logs/verifier, runs tests/test.sh as root (Harbor's
default verifier user), then reads the reward with a separate command. Nothing the agent
wrote can be in /tests or /logs/verifier, and none of its processes is alive.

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
import statistics

from deepgym.exceptions import (
    ActionError,
    SandboxDiedError,
    SandboxError,
    TimeoutError,
    VerifierError,
)
from deepgym.harbor.task import HARNESS_PATHS, STAGING_DIR, HarborTask, pack_files
from deepgym.json_reading import read_json
from deepgym.models import SCORE_TOLERANCE, VerifierResult, checked_score
from deepgym.sandbox import (
    ExecutionResult,
    _judged_zero,
    policy_sandbox_failure,
    solution_timeout,
)
from deepgym.sandboxes import ExecResult, Sandbox
from deepgym.session import SandboxBackend, resolve_outside

TESTS_DIR = '/tests'
REWARD_DIR = '/logs/verifier'
_TESTS_ARCHIVE = f'{STAGING_DIR}/tests.tgz'
# Image variables tests/test.sh may see, read before the restore with shell builtins.
_PASSED_ON = ('PATH', 'LANG', 'LC_ALL', 'TERM')
_IMAGE_ENV = "printf '%s\\0' " + ' '.join(f'"${{{name}-}}"' for name in _PASSED_ON)


def can_start(first_line: str) -> str:
    """Shell that exits 0 only if a test.sh whose first line is *first_line* can start:
    bash runs a file without "#!" itself; with one, the program it names must be there,
    and so must a program /usr/bin/env runs (found on PATH, or named by its path)."""
    return (
        f'set -f; line={shlex.quote(first_line)}; case $line in "#!"*) '
        'set -- ${line#??}; test -x "$1" || exit 1; case $1 in */env) shift; '
        '[ "$1" != -S ] || shift; [ $# -eq 0 ] || command -v -- "$1" > /dev/null;; esac;; esac'
    )


def _check_tests_start(
    backend: SandboxBackend, task: HarborTask, env: dict[str, str], *, offline: bool
) -> None:
    """Check that tests/test.sh can start on the clean grader, before any of the agent's
    files are there, as it will run: as root, with *env*, the very variables it gets, in
    the offline network namespace if *offline*. Nothing the agent wrote can change the
    answer, so if it can start here, a later failure to start is the agent's doing, the
    agent's 0 by its exit code.

    Raises:
        VerifierError: If it can't start: the task is broken.
    """
    first_line = task.tests['test.sh'].split(b'\n', 1)[0].decode('utf-8', 'replace')
    check = backend.exec_root(can_start(first_line), 60, offline=offline, env=env)
    if check.exit_code:
        # The check itself prints nothing; output is from what it ran under (a namespace, say).
        why = check.output.strip() or 'its "#!" program is missing'
        raise VerifierError(f'{TESTS_DIR}/test.sh can not start: {why}')


def grade(sandbox: Sandbox, task: HarborTask, workspace: bytes, workdir: str) -> ExecutionResult:
    """Grade *workspace*, an archive of the agent's *workdir*, with *task*'s tests.

    Args:
        sandbox: A fresh verifier sandbox, deleted after grading.
        task: The task whose tests/test.sh grades.
        workspace: The agent's archived artifacts or whole work directory.
        workdir: The agent's resolved working directory, used to locate its outputs.

    Returns:
        The reward as a verifier result, the tests' whole output, and their exit code; a
        judged 0 for whatever stops the tests or their reward once they started (see
        :func:`_run_tests`).

    Raises:
        SandboxError: If setting up the sandbox fails.
        VerifierError: If tests/test.sh can't start on the clean grader: the task is broken.
    """
    artifacts = task.resolved_artifacts(workdir)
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
        if dedicated:
            # Only the verifier image is present while we overlay its private tests.
            _stage_tests(sandbox, backend, task, preserve_baked=True)
        # Built once, on the clean grader: the start check and tests/test.sh get the same.
        env = _test_env(backend, task, image, workdir, *(source for source, _ in artifacts or ()))
        offline = task.verifier_network == 'no-network'
        _check_tests_start(backend, task, env, offline=offline)
        try:
            backend.restore_workdir(workspace, artifacts=artifacts, artifact_workdir=workdir)
        except ActionError as exc:
            # Extraction ran and rejected the submitted files.
            return _judged_zero(
                f'Could not restore the submission: {exc}', 'policy_sandbox_failure'
            )
        if not dedicated:
            _stage_tests(sandbox, backend, task, preserve_baked=False)
        return _run_tests(backend, task, env, offline=offline)
    finally:
        sandbox.delete()  # Never raises; a failed delete is logged, not traded for the grade.


def _run_tests(
    backend: SandboxBackend, task: HarborTask, env: dict[str, str], *, offline: bool
) -> ExecutionResult:
    """Run tests/test.sh on the restored submission, offline if *offline*, and read its reward.

    Before it starts, a failure is ours, with no verdict: the reward folder is emptied, so
    only what test.sh writes counts. Once it has started on the submission, whose code it
    may run as root, what stops it or its reward is the agent's 0: a timeout, a sandbox
    that died, an exit but 0, 1 and 2 (a test.sh that can no longer start included, see
    :func:`_check_tests_start`), or a reward that is missing, can't be read or isn't a
    score.

    Raises:
        SandboxError: If the reward folder can't be emptied, or the provider fails.
    """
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
    sandbox.upload(pack_files(task.tests), _TESTS_ARCHIVE)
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


def read_reward_command(directory: str) -> str:
    """Shell that prints the reward file's name, then its contents; ``none`` if missing.

    reward.json wins over reward.txt, as in Harbor (see the module docstring).
    """
    folder = shlex.quote(directory)
    return (
        f'for name in reward.json reward.txt; do if [ -f {folder}/"$name" ]; then '
        f'echo "$name"; cat {folder}/"$name"; exit $?; fi; done; echo none'
    )


def reward_result(listing: str, tests: ExecResult) -> VerifierResult:
    """Turn the output of :func:`read_reward_command` into a verifier result.

    reward.txt holds one number. reward.json maps labels to numbers: its ``reward`` is
    the score if present, else the mean of all of them, and each becomes a reward component.

    Raises:
        InvalidScoreError: If the score isn't a finite number in [0, 1].
        VerifierError: If tests/test.sh wrote no reward, or an unreadable one.
    """
    name, _, body = listing.partition('\n')
    components: dict[str, float] | None = None
    try:
        if name == 'reward.txt':
            score = float(body)
        elif name == 'reward.json':
            components = {str(key): float(value) for key, value in read_json(body).items()}
            score = (
                components['reward']
                if 'reward' in components
                else statistics.fmean(components.values())
            )
        else:
            raise VerifierError(
                f'tests/test.sh wrote no reward (exit {tests.exit_code}): {tests.output}'
            )
    # OverflowError: a whole number too large for a float, or a mean of values that overflows.
    except (ValueError, TypeError, AttributeError, OverflowError) as exc:
        raise VerifierError(f'Unreadable {name}: {body!r}') from exc
    score = checked_score(score)
    return VerifierResult(
        score=score,
        passed=score >= 1 - SCORE_TOLERANCE,
        details=f'{name}: {score:g} (tests/test.sh exit {tests.exit_code})',
        reward_components=components,
        metrics={'tests_exit_code': tests.exit_code},
    )
