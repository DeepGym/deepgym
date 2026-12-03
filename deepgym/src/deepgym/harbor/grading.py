"""Grade an agent's work directory in a fresh sandbox the agent never touched.

The agent hands over the declared artifacts, or its work directory for a legacy task.
The grader boots a fresh sandbox, stages the task's tests alongside any baked verifier
files, empties /logs/verifier, runs tests/test.sh as root (Harbor's
default verifier user), then reads the reward with a separate command. Nothing the agent
wrote can be in /tests or /logs/verifier, and none of its processes is alive.

The harness's own commands here run with an empty environment and only root-owned
folders on PATH. tests/test.sh gets an allowlisted environment: the image's PATH entries
that, resolved in the grader after the restore, lie outside the work directory; HOME;
the image's locale and TERM; and the task's ``[verifier].env``. Nothing else from the
image reaches it, so no startup variable (BASH_ENV, PYTHONSTARTUP, ...) can name a file
the agent left in the work directory.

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

from deepgym.exceptions import ActionError, SandboxError, TimeoutError, VerifierError
from deepgym.harbor.task import HARNESS_PATHS, STAGING_DIR, HarborTask, pack_files
from deepgym.json_reading import read_json
from deepgym.models import SCORE_TOLERANCE, VerifierResult, checked_score
from deepgym.sandbox import ExecutionResult, _judged_zero, solution_timeout
from deepgym.sandboxes import ExecResult, Sandbox
from deepgym.session import SandboxBackend, resolve_outside

TESTS_DIR = '/tests'
REWARD_DIR = '/logs/verifier'
_TESTS_ARCHIVE = f'{STAGING_DIR}/tests.tgz'
# Image variables tests/test.sh may see, read before the restore with shell builtins.
_PASSED_ON = ('PATH', 'LANG', 'LC_ALL', 'TERM')
_IMAGE_ENV = "printf '%s\\0' " + ' '.join(f'"${{{name}-}}"' for name in _PASSED_ON)


def grade(sandbox: Sandbox, task: HarborTask, workspace: bytes, workdir: str) -> ExecutionResult:
    """Grade *workspace*, an archive of the agent's *workdir*, with *task*'s tests.

    Args:
        sandbox: A fresh verifier sandbox, deleted after grading.
        task: The task whose tests/test.sh grades.
        workspace: The agent's archived artifacts or whole work directory.
        workdir: The agent's resolved working directory, used to locate its outputs.

    Returns:
        The reward as a verifier result, the tests' whole output, and their exit code. A
        reward the tests didn't write, or wrote unreadable or invalid, is a judged 0.

    Raises:
        SandboxError: If setting up the sandbox fails.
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
        image = image_env.output.split('\0')
        dedicated = bool(task.verifier_docker_image or task.verifier_dockerfile)
        if dedicated:
            # Only the verifier image is present while we overlay its private tests.
            _stage_tests(sandbox, backend, task, preserve_baked=True)
        try:
            backend.restore_workdir(workspace, artifacts=artifacts, artifact_workdir=workdir)
        except ActionError as exc:
            # Extraction ran and rejected the submitted files.
            return _judged_zero(
                f'Could not restore the submission: {exc}', 'policy_sandbox_failure'
            )
        if not dedicated:
            _stage_tests(sandbox, backend, task, preserve_baked=False)
        env = _test_env(
            backend,
            task,
            dict(zip(_PASSED_ON, image, strict=False)),
            workdir,
            *(source for source, _ in artifacts or ()),
        )
        timeout = math.ceil(task.verifier_timeout_sec)
        try:
            tests = backend.exec_root(
                f'{TESTS_DIR}/test.sh',
                timeout,
                offline=task.verifier_network == 'no-network',
                env=env,
            )
        except TimeoutError:
            return solution_timeout(timeout)
        listing = backend.exec_trusted(read_reward_command(REWARD_DIR), timeout=60)
        if listing.exit_code != 0:
            raise SandboxError(f'Could not read the grader reward: {listing.output}')
        if listing.output.strip() == 'none':
            # Tests ran against the agent's submission. A missing reward is a judged failure
            # even when the external test script itself used the reserved exit code 2.
            return _no_reward('tests/test.sh finished without writing a reward', tests)
        try:
            verdict = reward_result(listing.output, tests)
        except VerifierError as exc:  # an InvalidScoreError too
            # So is a reward that can't be read or isn't a score: the agent's code can make
            # the tests write one (a crash that turns passed/total into a division by zero).
            return _no_reward(f'tests/test.sh wrote no usable reward: {exc}', tests)
        return ExecutionResult(verdict, stderr=tests.output, exit_code=tests.exit_code)
    finally:
        sandbox.delete()  # Never raises; a failed delete is logged, not traded for the grade.


def _no_reward(details: str, tests: ExecResult) -> ExecutionResult:
    """Return the judged 0 of *tests* that ran on the agent's submission and left no reward
    to use."""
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
    clean = (
        f'test ! -L {TESTS_DIR} && rm -rf {REWARD_DIR}'
        if preserve_baked
        else f'rm -rf {TESTS_DIR} {REWARD_DIR}'
    )
    staged = backend.exec_trusted(
        f'{clean} && mkdir -p {TESTS_DIR} {REWARD_DIR} && '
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
