"""Verifier execution for DeepGym.

Runs verifier jobs (see :mod:`deepgym.judge`) locally or in a sandbox from any
provider (see :mod:`deepgym.sandboxes`), with the solution isolated from the
judge in both cases.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import logging
import re
import shlex
import subprocess
import time
from uuid import uuid4

from deepgym.answer_clock import answer_graded, answer_next
from deepgym.error_text import error_text
from deepgym.exceptions import (
    InvalidScoreError,
    PolicyProviderError,
    ProviderUnavailableError,
    SandboxError,
    SandboxUnreachableError,
    SandboxUnresponsiveError,
    TimeoutError,
    VerifierError,
    error_type_for,
)
from deepgym.json_reading import read_json_whole
from deepgym.judge import (
    DEADLINE_GRACE_S,
    SANDBOX_SETUP,
    JudgeJob,
    local_isolation_kind,
    local_judge,
    sandbox_judge,
    sandbox_uploads,
)
from deepgym.models import RunResult, VerifierResult, checked_score
from deepgym.process_groups import (
    INTERRUPTED,
    STOP_SHOWS_S,
    Held,
    kill_group_of,
    looks_cut_off,
    was_stopped,
)
from deepgym.process_output import Printed, as_text, async_output_of, output_of
from deepgym.sandboxes import TRUSTED_PATH, Sandbox, SandboxDiedError, SandboxTimeoutError
from deepgym.sandboxes.image_steps import setup_failure
from deepgym.sandboxes.protocol import STDERR_MARK
from deepgym.sandboxes.uploads import upload_to
from deepgym.verifier_template import NO_VALID_VERDICT

logger = logging.getLogger(__name__)

_ENV_KEY_PATTERN = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')
# How the line begins that DeepGym's code prints as a verifier ends, with the mark reversed.
_OWN_LINE = '{{"deepgym_mark": "{}", '

FAILED_AFTER_READING = "The verifier failed after reading the agent's output"
"""What the details of a session's judged 0 begin with if the verifier's output could not be read
(:data:`~deepgym.verifier_template.NO_VALID_VERDICT` after a run)."""


def _validate_env_vars(env_vars: dict[str, str] | None) -> None:
    """Validate environment variable keys are safe shell identifiers.

    Args:
        env_vars: Mapping of env var names to values. None is a no-op.

    Raises:
        SandboxError: If any key is not a valid shell identifier.
    """
    if not env_vars:
        return
    for key in env_vars:
        if not _ENV_KEY_PATTERN.match(key):
            raise SandboxError(
                f'Invalid environment variable name: {key!r}. '
                'Names must match [A-Za-z_][A-Za-z0-9_]*'
            )


class ExecutionResult:
    """Bundle verifier output with process-level diagnostics.

    Attributes:
        verifier_result: Parsed structured verifier output.
        stderr: Captured stderr from the verifier process.
        exit_code: Process exit code (0 = passed, 1 = failed, 2 = verifier error).
    """

    __slots__ = ('verifier_result', 'stderr', 'exit_code')

    def __init__(
        self,
        verifier_result: VerifierResult,
        stderr: str = '',
        exit_code: int = 0,
    ) -> None:
        self.verifier_result = verifier_result
        self.stderr = stderr
        self.exit_code = exit_code


def local_run_result(executed: ExecutionResult, elapsed_ms: float) -> RunResult:
    """Build the RunResult of a local run, recording how its solution was isolated.

    Raises:
        VerifierError: If the exit code doesn't back the result (see :func:`check_exit`).
    """
    result = build_run_result(
        executed.verifier_result,
        elapsed_ms,
        'local',
        stderr=executed.stderr,
        exit_code=executed.exit_code,
    )
    return result.model_copy(update={'isolation': local_isolation_kind()})


def check_exit(exit_code: int, score: float, passed: bool | None) -> None:
    """Accept a verifier's result only if its exit code backs it.

    Protocol exit codes: 0 passed, 1 failed, 2 verifier error. A failed run keeps
    its partial score but can't claim a pass, a reported verifier error carries no
    reward, and any other code (killed, timed out, crashed) means the verifier
    never finished, whatever it printed first. *passed* is None for a bare float,
    which only exit 0 backs.

    Raises:
        VerifierError: If the exit code doesn't back the result.
    """
    if exit_code == 0:
        return
    if passed is False and (exit_code == 1 or (exit_code == 2 and score == 0.0)):
        return
    raise VerifierError(
        f'Verifier exited {exit_code} after reporting score={score}, passed={passed}; '
        'only a clean exit (0, or 1 for a failed run) counts'
    )


def build_run_result(
    verifier_result: VerifierResult,
    elapsed_ms: float,
    sandbox_id: str,
    stderr: str = '',
    exit_code: int = 0,
) -> RunResult:
    """Build a RunResult from a VerifierResult with timing info.

    Args:
        verifier_result: Parsed verifier output.
        elapsed_ms: Wall-clock execution time in milliseconds.
        sandbox_id: Identifier for the sandbox (or 'local').
        stderr: Captured stderr from verifier execution.
        exit_code: Process exit code from verifier execution.

    Returns:
        A fully populated RunResult.

    Raises:
        VerifierError: If *exit_code* doesn't back the result (see :func:`check_exit`).
    """
    check_exit(exit_code, verifier_result.score, verifier_result.passed)
    result = RunResult(
        score=verifier_result.score,
        passed=verifier_result.passed,
        output=verifier_result.details or '',
        stderr=stderr,
        exit_code=exit_code,
        execution_time_ms=elapsed_ms,
        sandbox_id=sandbox_id,
        reward_components=verifier_result.reward_components,
        metrics=verifier_result.metrics,
        seed=verifier_result.seed,
        truncated=verifier_result.truncated,
        error_type=verifier_result.error_type,
        cases=verifier_result.cases,
    )
    result._execution_nonce = verifier_result._execution_nonce
    result._passed_as = verifier_result._passed_as
    return result


def error_result(exc: BaseException, sandbox_id: str = 'error') -> RunResult:
    """Return the zero-score result of a run that raised *exc* instead of being judged.

    Its ``error_type`` names the failure (see :func:`~deepgym.exceptions.error_type_for`),
    so ``has_verdict`` is False and trainers can mask it instead of learning from the 0.
    """
    result = RunResult(
        score=0.0,
        passed=False,
        output=error_text(exc),
        stderr='',
        exit_code=1,
        execution_time_ms=0.0,
        sandbox_id=sandbox_id,
        error_type=error_type_for(exc),
    )
    result._no_provider = isinstance(exc, ProviderUnavailableError)
    result._sandbox_died = isinstance(exc, SandboxDiedError)
    return result


def wrap_stderr(command: str, spare: str = '') -> tuple[str, str]:
    """Wrap *command* so its stderr comes back after its stdout, never mixed into it.

    Providers return a command's stdout and stderr as one stream, where a JSON line on
    stderr could pass for the verdict. The wrapper sends stderr to a private temp file
    and prints it last, as one base64 line behind a per-run marker. Base64 can't hold
    the marker or a newline, so that line is always the wrapper's own. The wrapper's own
    tools come from :data:`~deepgym.sandboxes.TRUSTED_PATH`, so nothing the solution
    plants on the image's PATH runs as root after it; *command* keeps the image's PATH.
    The wrapped command ends with *command*'s exit status, so others may follow it.
    With *spare*, a folder, the temp file is there when the usual one has no 1 MB left, or in
    memory (``/dev/shm``) when *spare* has none either. If that has none, it is in the usual one.

    Returns:
        The wrapped command and its marker, for :func:`split_wrapped_output`.
    """
    marker = f'{STDERR_MARK}{uuid4().hex}'
    path = f'PATH={TRUSTED_PATH}'
    make = 'mktemp'
    if spare:
        # df says what a user other than root has left, whom the command may run as.
        left = 'df -Pk "$d" | { read -r _; read -r _ _ _ left _; [ "$left" -ge 1024 ]; }'
        folders = f'"${{TMPDIR:-/tmp}}" {spare} /dev/shm'
        make = f'for d in {folders}; do {left} && mktemp -p "$d" && exit; done 2>/dev/null; mktemp'
    wrapped = (
        f'err=$({path}; {make}) && '
        f'{{ {command} 2>"$err"; rc=$?; printf "\\n%s " {marker}; '
        f'({path}; base64 < "$err" | tr -d "\\n"; rm -f "$err"); (exit $rc); }}'
    )
    return wrapped, marker


def split_wrapped_output(output: str, marker: str) -> tuple[str, str]:
    """Return (stdout, stderr) of a command wrapped by :func:`wrap_stderr`.

    Only the last line can carry the marker; an earlier copy is just stdout. Without it
    (the wrapper didn't finish), or with more than base64 after it (a provider that returns
    stderr last appended the shell's own message, such as bash's "Killed" for the command),
    the whole output counts as stdout.
    """
    stdout, _, last = output.rstrip('\n').rpartition('\n')
    tag, _, encoded = last.partition(' ')
    if tag != marker:
        return output, ''
    try:
        decoded = base64.b64decode(encoded.strip(), validate=True)
    except binascii.Error:
        return output, ''
    return stdout, decoded.decode('utf-8', 'replace').strip()


def parse_wrapped_output(
    output: str,
    marker: str,
    exit_code: int,
    consulted_mark: str | None = None,
) -> ExecutionResult:
    """Parse the verdict from the stdout of a command wrapped by :func:`wrap_stderr`, as
    :func:`judge_verdict` does.

    Raises:
        InvalidScoreError: If the score is NaN, infinite, or outside [0, 1] before the
            solution started.
        VerifierError: If stdout has no protocol JSON before the solution started.
    """
    stdout, stderr = split_wrapped_output(output, marker)
    return judge_verdict(stdout, stderr, exit_code, consulted_mark)


def judge_verdict(
    stdout: str,
    stderr: str,
    exit_code: int,
    consulted_mark: str | None = None,
) -> ExecutionResult:
    """Parse the verdict a judge printed on *stdout*.

    A judge that printed none after announcing the solution's start (*consulted_mark* in
    its stdout), or that ended abnormally then (killed by a signal, or any exit but the
    protocol's 0, 1 and 2), whatever it printed before, was ended through the solution,
    the only untrusted code it ran: killed, starved of memory or processes. That is the
    solution's judged 0 (``solution_error``), or ending its judge would dodge the score.
    So is an invalid score printed then, as the verifier template rules for a verifier
    function: the score came from the solution's output. Before then, it has no verdict.

    The verdict is what the verifier itself says, whatever else was printed (see
    :func:`own_verdict`).

    The start can be announced past the verifier's own stdout (see :func:`without_past`). If that
    verifier ended with exit code 0, it may have printed a verdict that nobody can tell from what
    else is there. So a run without one stays without one then, unless the solution has printed
    DeepGym's own line too (see :func:`ended_twice`).

    Raises:
        InvalidScoreError: If the score is NaN, infinite, or outside [0, 1] before the
            solution started.
        VerifierError: If stdout has no protocol JSON before the solution started.
    """
    consulted = False
    if consulted_mark:
        printed, stdout = stdout, without_past(stdout, consulted_mark)
        told_past = exit_code or ended_twice(stdout, consulted_mark)
        consulted = consulted_mark in (printed if told_past else stdout)
    if consulted and exit_code not in (0, 1, 2):
        details = f'The judge ended abnormally (exit {exit_code}) after the solution ran'
        return _judged_zero(details, 'solution_error', {'verifier_exit_code': exit_code})
    try:
        if consulted_mark:
            stdout = own_verdict(stdout, consulted_mark).replace(f'\n{consulted_mark}\n', '\n')
        verdict = parse_verifier_output(stdout.strip(), f'exit_code={exit_code} stderr: {stderr!r}')
    except VerifierError as exc:  # an InvalidScoreError too
        if not consulted:
            raise
        details = f'{NO_VALID_VERDICT}: {exc}'
        return _judged_zero(details, 'solution_error')
    verdict._execution_nonce = consulted_mark
    return ExecutionResult(verdict, stderr=stderr, exit_code=exit_code)


def _judged_zero(
    details: str, error_type: str, metrics: dict[str, int | str] | None = None
) -> ExecutionResult:
    """Return a judged 0 with the model fault *error_type* (see ``MODEL_FAULT_ERRORS``). Its
    exit code is the protocol's 1, so *metrics* holds the code a killed verifier ended with."""
    verdict = VerifierResult(
        score=0.0, passed=False, details=details, error_type=error_type, metrics=metrics
    )
    return ExecutionResult(verdict, exit_code=1)


def policy_sandbox_failure(exc: BaseException) -> ExecutionResult:
    """Return the judged 0 of a run whose sandbox died after the solution started.

    The solution is the only untrusted code in the sandbox, so it killed or exhausted the
    sandbox: a model fault (``policy_sandbox_failure``), or breaking the sandbox would
    dodge the score. A sandbox that dies before then (creation, setup, uploads, the
    verifier loading its own fixtures) is a :class:`~deepgym.exceptions.SandboxError`,
    with no verdict.
    """
    details = f'The sandbox died while the solution ran: {error_text(exc)}'
    return _judged_zero(details, 'policy_sandbox_failure', {'failure_kind': failure_kind(exc)})


def failure_kind(exc: BaseException) -> str:
    """The name of the error behind a judged 0, for its ``metrics['failure_kind']``: the type of
    *exc*. A sandbox that broke, but that its provider still calls running, keeps the name
    ``SandboxUnresponsiveError`` also where that is only a cause of *exc*. A provider failure
    that was charged to the agent (:class:`~deepgym.exceptions.PolicyProviderError`) goes by
    the name of that failure, such as ``HTTP 502``."""
    if isinstance(exc, PolicyProviderError) and exc.behind:
        return exc.behind
    cause: BaseException | None = exc
    while cause is not None:
        if isinstance(cause, SandboxUnresponsiveError):
            return SandboxUnresponsiveError.__name__
        cause = cause.__cause__
    return type(exc).__name__


def solution_timeout(timeout: int) -> ExecutionResult:
    """Return the judged 0 of a run that outran its time limit after the solution started:
    the verifier was busy with what the solution gave it (a regex it made backtrack, say)."""
    return _judged_zero(f'The run exceeded {timeout}s after the solution ran', 'solution_timeout')


def judge_timeout(job: JudgeJob, exc: SandboxTimeoutError) -> ExecutionResult:
    """Return the judged 0 of a sandbox run of *job* that timed out after the judge
    announced the solution's start (``job.consulted_mark`` in what *exc* says it printed).

    Raises:
        TimeoutError: If it timed out before then, or its provider returned nothing it printed.
    """
    if job.consulted_mark in exc.output:
        return solution_timeout(job.timeout)
    raise TimeoutError(f'Verifier exceeded {job.timeout}s') from exc


def run_judge_in_sandbox(sandbox: Sandbox, job: JudgeJob) -> ExecutionResult:
    """Run *job*'s verifier in *sandbox*.

    The solution runs as a separate, unprivileged user with no capabilities and no
    network: the provider blocks it, or the solution gets its own offline network
    namespace. A sandbox that dies, or a run that times out, after the judge announced
    the solution's start (``job.consulted_mark`` in what it printed) is the solution's
    doing (see :func:`policy_sandbox_failure` and :func:`solution_timeout`). Before that,
    or where the provider returns nothing the judge printed, it has no verdict.

    Raises:
        SandboxError: If setting up users or uploading files fails, if the solution
            can't be cut off the network, or if the provider fails to run the verifier.
        TimeoutError: If the verifier outruns its time budget.
        VerifierError: If the verifier prints no protocol JSON.
    """
    _validate_env_vars(job.env_vars)
    try:
        setup = sandbox.exec(f'bash -c {shlex.quote(SANDBOX_SETUP)}', timeout=60)
        if setup.exit_code != 0:
            raise SandboxError(f'Judge setup failed: {setup_failure(setup.output)}')
        upload_to(sandbox, sandbox_uploads(job))
    except SandboxError:
        raise
    except Exception as exc:
        raise SandboxError(f'Failed to set up the judge: {exc}') from exc
    command, env = sandbox_judge(job, setup.output, require_offline=not sandbox.network_blocked)
    command, marker = wrap_stderr(command)
    answer_next(sandbox)
    try:
        response = sandbox.exec(command, env=env, timeout=job.host_timeout)
    except SandboxTimeoutError as exc:
        return judge_timeout(job, exc)
    except SandboxDiedError as exc:
        if job.consulted_mark in exc.output:
            return policy_sandbox_failure(exc)
        raise
    except SandboxError:
        raise
    except Exception as exc:
        # The provider couldn't run the command or report back: an outage, not a verdict.
        raise SandboxError(f'Verifier execution failed: {exc}') from exc
    # Exit codes 0 (passed) and 1 (failed) are normal verifier outcomes, so parse regardless.
    return parse_wrapped_output(
        response.output,
        marker,
        response.exit_code,
        job.consulted_mark,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def parse_verifier_output(stdout: str, context: str = '') -> VerifierResult:
    """Parse the last JSON line of verifier stdout into a VerifierResult.

    Args:
        stdout: Verifier stdout.
        context: Extra diagnostics (exit code, stderr) for the error message.

    Raises:
        InvalidScoreError: If the score is NaN, infinite, or outside [0, 1].
        VerifierError: If there is no JSON line or it does not match the protocol.
    """
    json_str = _extract_json_line(stdout)
    if json_str is None:
        raise VerifierError(f'Verifier did not produce valid JSON. stdout: {stdout!r} {context}')
    try:
        data = read_json_whole(json_str)  # accepts NaN/Infinity, so they're caught below
    except ValueError as exc:
        message = f'Failed to parse verifier JSON: {exc}. Print it with json.dumps'
        raise VerifierError(f'{message}. Raw: {json_str!r}') from exc
    if not isinstance(data, dict):
        raise VerifierError(f'Verifier JSON is not an object. Raw: {json_str!r}')
    if data.get('error_type') == 'invalid_score':
        raise InvalidScoreError(data.get('details') or 'Verifier returned an invalid score')
    if 'score' in data:
        data['score'] = checked_score(data['score'])
    if missing := [f'"{name}"' for name in ('score', 'passed') if name not in data]:
        found = f'only {", ".join(data)}' if data else 'it is empty'
        message = (
            f'Verifier JSON has no {" and no ".join(missing)}, {found}; print "score" and '
            '"passed", with "passed" true only if the answer solves the task'
        )
        if {'score', 'passed', 'error_type'}.isdisjoint(data):
            message += (
                '. If a program that the verifier starts logs in JSON, give it '
                'stdout=subprocess.DEVNULL or a file'
            )
        raise VerifierError(message)
    try:
        result = VerifierResult.model_validate(data)
    except ValueError as exc:
        raise VerifierError(f'Failed to parse verifier JSON: {exc}. Raw: {json_str!r}') from exc
    if not isinstance(data['passed'], bool):
        result._passed_as = data['passed']
    return result


def _extract_json_line(stdout: str) -> str | None:
    """Return the last line of *stdout* that looks like a JSON object."""
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith('{') and stripped.endswith('}'):
            return stripped
    return None


def without_past(printed: str, mark: str = '[0-9a-f]{32}') -> str:
    """Return *printed* without what announces the solution's start past the verifier's own stdout,
    which leads elsewhere at that moment: *mark* with ``:past`` behind it (see ``_dg_announce`` in
    :mod:`deepgym.verifier_template`), or any such mark. Another process may write it, in the middle
    of any line, a verdict's too. It has no line break, so nothing else goes with it. In an answer's
    words that the verifier prints it stays, in capitals (see :mod:`deepgym.own_print`)."""
    return re.sub(f'{mark}:past', '', printed)


def has_verdict(printed: str) -> bool:
    """Whether a judge has *printed* a line that can be its verdict."""
    return _extract_json_line(without_past(printed)) is not None


def ended_twice(stdout: str, mark: str) -> bool:
    """Whether *stdout* has two of what DeepGym's code prints as a verifier ends (see
    :func:`own_verdict`). It prints one, so the other came from the answer."""
    own = mark[::-1]
    return stdout.count(_OWN_LINE.format(own)) + stdout.splitlines().count(own) > 1


def own_verdict(stdout: str, mark: str) -> str:
    """Return the verdict that the verifier gave, among all that was printed on *stdout*: the line
    of DeepGym's code that starts with *mark* reversed. Nothing else counts then, even if a server's
    output broke that line apart and nobody can read it. If it says that the verifier printed no
    verdict, return what else was printed, without its JSON.

    Return all of *stdout* if that code said, by the reversed *mark* on a line of its own, that it
    can't tell who printed the verdict: its last line of JSON counts. So too if that code said
    nothing, as after a kill. It says one of these once. The other time it was the answer, and
    there is no verdict (see :func:`ended_twice`)."""
    if ended_twice(stdout, mark):
        return ''
    own = mark[::-1]
    before, found, line = stdout.rpartition(_OWN_LINE.format(own))
    if not found:
        return stdout.replace(f'\n{own}\n', '\n')
    line, _, after = line.partition('\n')
    if line != '"verdict": null}':
        return '{' + line
    lines = (before[:-1] + after).splitlines(keepends=True)
    return ''.join(line for line in lines if '{' not in line or not _extract_json_line(line))


# ---------------------------------------------------------------------------
# Local executor (no Daytona required)
# ---------------------------------------------------------------------------


def _verdict_here(
    stdout: str, stderr: str, exit_code: int, mark: str, stopped: bool
) -> ExecutionResult:
    """:func:`judge_verdict` for a judge on this machine. If a stop of everything came before it had
    ended (*stopped*, see :func:`~deepgym.process_groups.was_stopped`), that may have ended what it
    ran. So only full marks count then.

    Raises:
        SandboxUnreachableError: If it was *stopped* and gave less.
        VerifierError: As :func:`judge_verdict` does, if it was not.
    """
    try:
        judged = judge_verdict(stdout, stderr.strip(), exit_code, mark)
    except VerifierError:
        if not stopped:
            raise
    else:
        if not stopped or judged.verifier_result.score == 1:
            return judged
    raise SandboxUnreachableError(INTERRUPTED)


class LocalExecutor:
    """Run verifiers locally, with the solution in a sandboxed subprocess where available.

    *confined* puts each whole judge run in the sandbox too (see
    :func:`~deepgym.judge.local_judge`).
    """

    def __init__(self, *, confined: bool = False) -> None:
        self.confined = confined

    def run(self, job: JudgeJob) -> ExecutionResult:
        """Run *job*'s verifier as a local subprocess.

        However the run ends, the verifier's process group is killed, with what the
        verifier left running, as :class:`AsyncLocalExecutor` does. So it is if this
        process dies first (see :func:`~deepgym.process_groups.watch_group`). If the run
        times out or is interrupted, the verifier is also reaped. A timeout after the
        judge announced the solution's start is a judged 0 (see :func:`solution_timeout`).

        Raises:
            SandboxUnreachableError: If a stop of everything has ended the verifier.
            TimeoutError: If the verifier outruns its time budget before the solution starts.
            VerifierError: If the verifier prints no protocol JSON.
        """
        _validate_env_vars(job.env_vars)
        with local_judge(job, confined=self.confined) as (argv, env, cwd), Held(argv) as held:
            answer_next()
            proc = subprocess.Popen(
                held.argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors='replace',
                cwd=cwd,
                env=env,
                start_new_session=True,
                pass_fds=held.pass_fds,
            )
            try:
                held.release(proc.pid)
                stdout, stderr = output_of(proc, job.host_timeout, has_verdict)
            except BaseException as exc:
                kill_group_of(proc)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=DEADLINE_GRACE_S)
                if not isinstance(exc, subprocess.TimeoutExpired):
                    raise
                if job.consulted_mark in as_text(exc.stdout):
                    return answer_graded(solution_timeout(job.timeout))
                raise TimeoutError(f'Local verifier exceeded {job.timeout}s') from exc
            kill_group_of(proc)
            code = proc.returncode
            stopped = was_stopped(held.watcher, wait=looks_cut_off(code, stderr))
            return answer_graded(_verdict_here(stdout, stderr, code, job.consulted_mark, stopped))


class AsyncLocalExecutor:
    """Async version of LocalExecutor using asyncio.subprocess."""

    async def run(self, job: JudgeJob) -> ExecutionResult:
        """Run *job*'s verifier as a local subprocess without blocking the event loop.

        However the run ends, the verifier's process group is killed, with what the
        verifier left running. So it is if this process dies first (see
        :func:`~deepgym.process_groups.watch_group`). If the run times out or is
        cancelled, the group is killed first, and the verifier reaped. A timeout after the
        judge announced the solution's start is a judged 0 (see :func:`solution_timeout`).

        Raises:
            SandboxUnreachableError: If a stop of everything has ended the verifier.
            TimeoutError: If the verifier outruns its time budget before the solution starts.
            VerifierError: If the verifier prints no protocol JSON.
        """
        _validate_env_vars(job.env_vars)
        with (
            local_judge(job) as (argv, env, cwd),
            Held(argv) as held,
            Printed() as out,
            Printed() as err,
        ):
            proc = await asyncio.create_subprocess_exec(
                *held.argv,
                stdin=subprocess.DEVNULL,
                stdout=out.end,
                stderr=err.end,
                cwd=cwd,
                env=env,
                start_new_session=True,
                pass_fds=held.pass_fds,
            )
            try:
                out.end.close()
                err.end.close()
                held.release(proc.pid)
                stdout, stderr = await async_output_of(
                    proc, out, err, job.host_timeout, has_verdict
                )
            except BaseException as exc:
                kill_group_of(proc)
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(proc.wait(), DEADLINE_GRACE_S)
                if not isinstance(exc, asyncio.TimeoutError):
                    raise
                if job.consulted_mark in out.text():
                    return solution_timeout(job.timeout)
                raise TimeoutError(f'Async local verifier exceeded {job.timeout}s') from exc
            kill_group_of(proc)
        code = proc.returncode if proc.returncode is not None else -1
        until = time.monotonic() + STOP_SHOWS_S * looks_cut_off(code, stderr)
        while time.monotonic() < until and not was_stopped(held.watcher, wait=False):
            await asyncio.sleep(0.01)
        stopped = was_stopped(held.watcher, wait=False)
        return _verdict_here(stdout, stderr, code, job.consulted_mark, stopped)
