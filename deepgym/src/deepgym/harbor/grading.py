"""Grade a Harbor submission in a fresh sandbox.

An archive carries the declared artifacts or a legacy work directory. An E2B snapshot
carries memory and disk, so the grader stops what the agent's user left running unless
that user is root. The grader stages the original tests for root alone, clears
/logs/verifier, runs tests/test.sh as root and reads the reward with a separate command.

The harness's own commands here run with an empty environment and only root-owned
folders on PATH. tests/test.sh gets an allowlisted environment, built once before the
restore and used by the check that it can start too: the image's PATH entries that,
resolved in the grader, lie outside the work directory (for a snapshot see
:func:`~deepgym.harbor.snapshot.path_for_tests`); HOME;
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

from deepgym.answer_clock import answer_graded
from deepgym.error_text import error_text
from deepgym.exceptions import (
    ActionError,
    SandboxDiedError,
    SandboxError,
    TimeoutError,
    VerifierError,
)
from deepgym.harbor.outcomes import failure_metrics, grader_setup, setup_zero
from deepgym.harbor.output_folder import place_undeclared
from deepgym.harbor.report_file import Report, look_for_reward, read_left, with_remark
from deepgym.harbor.reward_file import reward_result
from deepgym.harbor.snapshot import (
    TESTS_DIR,
    Snapshot,
    check_snapshot_workdir,
    path_for_tests,
    reset,
    take_over,
)
from deepgym.harbor.task import HARNESS_PATHS, STAGING_DIR, HarborTask, pack_files
from deepgym.models import VerifierResult
from deepgym.sandbox import (
    ExecutionResult,
    policy_sandbox_failure,
    solution_timeout,
)
from deepgym.sandboxes import ExecResult, Sandbox
from deepgym.session import OUTPUT_DIR, SandboxBackend, resolve_outside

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


def check_snapshot_start(sandbox: Sandbox, backend: SandboxBackend, task: HarborTask) -> None:
    """Before any agent action, test the interpreter a snapshot grader will need."""
    if task.tests['test.sh'].startswith(b'#!'):
        env = _test_env(task, _snapshot_env(backend))
        _check_tests_start(
            sandbox, backend, task, env, offline=task.verifier_network == 'no-network'
        )


def _check_tests_start(
    sandbox: Sandbox,
    backend: SandboxBackend,
    task: HarborTask,
    env: dict[str, str],
    *,
    offline: bool,
) -> None:
    """Run just the interpreter line with the verifier's environment and network.

    An archive grader checks before restoring the submission. For a snapshot
    we check twice. A VerifierError on the clean image means a broken task.
    On the restored disk, grader_setup charges a failed probe to the submission.
    Bash handles a script without a "#!" itself and needs no probe.
    """
    first_line = task.tests['test.sh'].split(b'\n', 1)[0]
    if not first_line.startswith(b'#!'):
        return
    sandbox.upload(first_line + b'\n', _FIRST_LINE)
    # A new file mktemp makes, so the probe never replaces a task's file or follows a link.
    made = backend.exec_trusted(
        f'mkdir -p {TESTS_DIR} && probe=$(mktemp {_START_PROBE})'
        f' && cat {_FIRST_LINE} > "$probe"'
        f' && rm -f {_FIRST_LINE} && chmod +x "$probe" && echo "$probe"',
        timeout=60,
    )
    if made.exit_code:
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
    outputs: bytes = b'',
    snapshot: Snapshot | None = None,
) -> ExecutionResult:
    """Run *task*'s tests against the submitted archive or restored filesystem.

    Args:
        sandbox: A fresh verifier sandbox, deleted after grading.
        task: The task whose tests/test.sh grades.
        workspace: The archive to restore, empty for a snapshot.
        outputs: The archive of Harbor's folder for outputs, empty for nothing.
        snapshot: The stopped session and its full VM snapshot, when applicable.
        workdir: The agent's resolved working directory, used to locate its outputs.

    Returns:
        The verifier result, test output and exit code (see :func:`_run_tests`).

    Raises:
        SandboxError: If setting up the sandbox fails.
        OutputsNotPlacedError: If *outputs* can't be put in place: grade again without them.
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
            by_path=artifacts is None,
            public_network=task.verifier_network == 'public',
            reserved=HARNESS_PATHS,
            packs=True,
        )
    try:
        dedicated = task.has_own_grader
        submitted = (backend.output_dir, *(source for source, _ in artifacts or ()))
        env = _prepare_grader(sandbox, backend, task, dedicated, workdir, *submitted)
        offline = task.verifier_network == 'no-network'
        if not snapshot:
            backend.restore_workdir(workspace, artifacts=artifacts, artifact_workdir=workdir)
        if outputs:
            place_undeclared(backend, outputs, workdir)
        if not dedicated:
            _stage_tests(sandbox, backend, task, preserve_baked=False)
        return answer_graded(_run_tests(backend, task, env, offline=offline))
    except ActionError as exc:
        return answer_graded(setup_zero(exc, 'grader_setup'))
    finally:
        sandbox.delete()  # Never raises; a failed delete is logged, not traded for the grade.


def _prepare_grader(
    sandbox: Sandbox,
    backend: SandboxBackend,
    task: HarborTask,
    dedicated: bool,
    workdir: str,
    *submitted: str,
) -> dict[str, str]:
    """Prepare the image and check the interpreter before taking over the submission."""
    with grader_setup(backend.from_snapshot):
        if backend.from_snapshot:
            backend._check_path()
            if backend._agent_uid > 0:  # root's kill would end the grader's processes too
                backend.stop_agent_processes()
            check_snapshot_workdir(backend)
            image = _snapshot_env(backend)
            reset(backend)
        else:
            image_env = sandbox.exec(_IMAGE_ENV, cwd='/', timeout=30)
            if image_env.exit_code:
                raise SandboxError(f'Could not read the grader environment: {image_env.output}')
            image = dict(zip(_PASSED_ON, image_env.output.split('\0'), strict=False))
            image['PATH'] = resolve_outside(backend, image.get('PATH', ''), workdir, *submitted)
    if dedicated:
        _stage_tests(sandbox, backend, task, preserve_baked=True)
    with grader_setup(backend.from_snapshot):
        env = _test_env(task, image)
        offline = task.verifier_network == 'no-network'
        _check_tests_start(sandbox, backend, task, env, offline=offline)
        if backend.from_snapshot:
            take_over(backend)
    return env


def _run_tests(
    backend: SandboxBackend, task: HarborTask, env: dict[str, str], *, offline: bool
) -> ExecutionResult:
    """Run tests/test.sh on the restored submission, offline if *offline*, and read its reward.

    Empty the reward folder so only what test.sh writes counts, and have Harbor's folder for
    outputs there, as some tests write to it. A snapshot can
    already have a full disk. Once the test starts on the submission, whose code it
    may run as root, what stops it or its reward is the agent's 0: a timeout, a sandbox
    that died, an exit but 0, 1 and 2 (a test.sh that can no longer start included, see
    :func:`_check_tests_start`), or a reward that is missing, can't be read or isn't a
    score.

    Raises:
        SandboxError: If the reward folder can't be emptied, or the provider fails.
    """
    with grader_setup(backend.from_snapshot):
        cleared = backend.exec_trusted(
            f'rm -rf {REWARD_DIR} && mkdir -p {REWARD_DIR} && '
            f'{{ mkdir -p {OUTPUT_DIR} 2>/dev/null || true; }}',
            timeout=60,
        )
        if cleared.exit_code != 0:
            raise SandboxError(f'Could not empty {REWARD_DIR}: {cleared.output}')
    timeout = math.ceil(task.verifier_timeout_sec)
    backend.policy_next()
    try:
        tests = backend.exec_root(f'{TESTS_DIR}/test.sh', timeout, offline=offline, env=env)
    except TimeoutError:
        return solution_timeout(timeout)
    except SandboxDiedError as exc:  # its code can kill the sandbox (kill -9 1, as root)
        return policy_sandbox_failure(exc)
    if tests.exit_code not in (0, 1, 2):
        # The agent's code can end it so (pytest exits 3 to 5 on an internal error, a usage
        # error or no tests), whatever reward it wrote, or that end would dodge the score.
        written, report = look_for_reward(backend, REWARD_DIR)
        so = {
            True: ', so the reward it wrote does not count (only after exit 0, 1 or 2)',
            False: ' and wrote no reward',
        }
        ended = f'tests/test.sh ended with exit {tests.exit_code}{so.get(written, "")}'
        return _no_reward(ended, tests, written=written, report=report)
    unreadable = 'the reward tests/test.sh left could not be read'
    try:
        listing, report = read_left(backend, REWARD_DIR)
    except (TimeoutError, SandboxDiedError) as exc:  # what it left there (a huge file, say)
        return _no_reward(f'{unreadable}: {error_text(exc)}', tests, exc)
    if listing.exit_code != 0 or not listing.output.strip():
        # It prints a file's name or "none", so if nothing came back the output was lost.
        failure = SandboxError(listing.output or 'the command printed nothing')
        return _no_reward(f'{unreadable}: {failure}', tests, failure)
    if listing.output.strip() == 'none':
        # A missing reward is a judged failure even when the external test script itself
        # used the reserved exit code 2.
        ended = 'tests/test.sh finished without writing a reward'
        return _no_reward(ended, tests, written=False, report=report)
    try:
        verdict = reward_result(listing.output, tests)
    except VerifierError as exc:  # an InvalidScoreError too
        # So is a reward that can't be read or isn't a score: the agent's code can make
        # the tests write one (a crash that turns passed/total into a division by zero).
        ended = f'tests/test.sh wrote no usable reward: {exc}'
        return _no_reward(ended, tests, written=True, report=report)
    update = {
        'details': with_remark(verdict.details, report, verdict.score),
        'cases': report.cases,
    }
    verdict = verdict.model_copy(update=update)
    return ExecutionResult(verdict, stderr=tests.output, exit_code=tests.exit_code)


def _no_reward(
    details: str,
    tests: ExecResult,
    failure: Exception | None = None,
    *,
    written: bool | None = None,
    report: Report = Report(),
) -> ExecutionResult:
    """Return the judged 0 of *tests* that ran on the agent's submission and left no reward
    to use: none, one that can't be read or isn't a score, or an abnormal end. *failure* is
    what stopped DeepGym from reading it, which the metrics then name. They also say whether one
    was *written*, None if that is not known."""
    failed = failure_metrics('reward', failure) if failure else {}
    return ExecutionResult(
        VerifierResult(
            score=0.0,
            passed=False,
            error_type='policy_sandbox_failure',
            details=with_remark(details, report, 0.0),
            cases=report.cases,
            metrics={'tests_exit_code': tests.exit_code, 'reward_written': written, **failed},
        ),
        stderr=tests.output,
        exit_code=1,
    )


def _stage_tests(
    sandbox: Sandbox, backend: SandboxBackend, task: HarborTask, *, preserve_baked: bool
) -> None:
    archive = pack_files(task.tests)
    with grader_setup(backend.from_snapshot):
        sandbox.upload(archive, _TESTS_ARCHIVE)
        clean = f'test ! -L {TESTS_DIR}' if preserve_baked else f'rm -rf {TESTS_DIR}'
        staged = backend.exec_trusted(
            f'{clean} && mkdir -p {TESTS_DIR} && chmod 700 {TESTS_DIR} && '
            f'tar -xzf {_TESTS_ARCHIVE} -C {TESTS_DIR} && rm -f {_TESTS_ARCHIVE} && '
            f'chmod +x {TESTS_DIR}/test.sh && chmod -R go-rwx {TESTS_DIR}',
            timeout=120,
        )
        if staged.exit_code != 0:
            raise SandboxError(f'Failed to stage the tests: {staged.output}')


def _snapshot_env(backend: SandboxBackend) -> dict[str, str]:
    """What the image gives the tests on a snapshot, as read before the agent started."""
    image = {name: backend._image.get(name, '') for name in _PASSED_ON}
    return image | {'PATH': path_for_tests(backend)}


def _test_env(task: HarborTask, image: dict[str, str]) -> dict[str, str]:
    """The only variables tests/test.sh gets (see the module docstring)."""
    basics = {name: value for name, value in image.items() if value}
    return {**basics, 'HOME': '/root', **task.verifier_env, 'PATH': image['PATH']}
