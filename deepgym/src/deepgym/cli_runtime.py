"""Supervise opt-in CLI agents inside an isolated sandbox network namespace.

The one provider API key the CLI needs goes into the sandbox for the run, in the CLI's
environment only, so the model and its subprocesses can read it. Nothing here puts it in a
command line, a log, a trace or a file in the work directory, and :mod:`deepgym.redaction`
hides it in the events, the output and the supervisor errors captured here. The CONNECT
proxy limits destination host and port, not HTTPS routes, account spending, or request
contents. Provider-reported usage is untrusted and delayed.
"""

from __future__ import annotations

import base64
import codecs
import functools
import json
import logging
import math
import re
import shlex
import time
from collections.abc import Callable, Collection
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from deepgym._cli_worker import INIT, PROVIDER_HOSTS, REASONING_EFFORTS, UNPOLLED_S
from deepgym.cli_codex_log import CODEX_LOG
from deepgym.cli_host_login import HostRelay
from deepgym.cli_relay import Forwarder, check_relayed
from deepgym.cli_relay_poll import read_answer
from deepgym.cli_relay_retry import again
from deepgym.exceptions import (
    IncompatibleTaskError,
    SandboxError,
    SandboxExpiredError,
    SandboxUnreachableError,
)
from deepgym.glossary import TERMINATION_WORDS
from deepgym.hidden_kept import hand_over
from deepgym.json_reading import read_json, read_json_cut, read_json_whole, whole_characters
from deepgym.json_redaction import overwrite, redact_json, redact_run
from deepgym.json_walk import nesting
from deepgym.redaction import MARK, redact_text, redactor
from deepgym.sandboxes import ExecResult, SandboxTimeoutError, sealed_path
from deepgym.secret_finding import Found

if TYPE_CHECKING:
    from deepgym.session import SandboxBackend

logger = logging.getLogger(__name__)
EventObserver = Callable[[dict[str, JsonValue]], str | None]
_WORKER = Path(__file__).with_name('_cli_worker.py')
_PROTECT = _WORKER.with_name('_cli_protect.py')  # with sealed_path.py, its check
_SEALED_PATH = Path(sealed_path.__file__)
CLI_EGRESS_HOSTS: tuple[str, ...] = tuple(PROVIDER_HOSTS.values())
"""Every host a CLI agent's transport connects to: what a provider that allowlists egress
(Modal, E2B) lets a session's sandbox reach when its environment sets ``cli_provider_egress``."""

# Each CLI's command, and what starts it without its web search tool. The provider runs
# that tool, so a search leaves the sandbox whatever its network rule says.
_WEB_SEARCH_OFF = {
    'anthropic': ('claude', ('--disallowedTools', 'WebSearch')),
    'openai': ('codex', ('--web-search', 'disabled')),
}
# Runs in the sandbox on every poll. The supervisor holds its lock from before its launch
# returns until its process ends, and writes status.json before that. So the lock is
# probed before the status is read: free with no status means it died, never that it is
# about to report. The status is read before the output, so a finished run's output is whole.
# Only the supervisor creates the output file, right before it starts the CLI, so whether
# the CLI was started is settled once the supervisor is gone, whatever the CLI prints later.
_POLL = """\
import base64, fcntl, json, sys
from pathlib import Path

directory, offset = Path(sys.argv[1]), int(sys.argv[2])
(directory / 'request.json').touch(exist_ok=True)
try:
    with (directory / 'alive').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    alive = False
except BlockingIOError:
    alive = True
except FileNotFoundError:
    alive = False
report, output = directory / 'status.json', directory / 'output'
status = json.loads(report.read_text()) if report.exists() else None
data = b''
if output.exists():
    with output.open('rb') as stream:
        stream.seek(offset)
        data = stream.read()
packet = {'status': status, 'alive': alive, 'started': output.exists()}
print(json.dumps({'data': base64.b64encode(data).decode(), **packet}))
"""
_PACKET = frozenset({'data', 'status', 'alive', 'started'})  # what _POLL prints

_CUSTOM_HEADERS = 'ANTHROPIC_CUSTOM_HEADERS'
_WORKSPACE_HEADER = 'anthropic-workspace-id: '
# The id is redacted, and refused in argv, wherever it appears as a substring: a short one
# would cut into ordinary words ('e' is in 'claude' and in 'type'). Eight characters is a
# lower bound, not a format: the id in Anthropic's API reference has 31.
_WORKSPACE_ID = re.compile(r'[A-Za-z0-9_-]{8,}')


def workspace_env(workspace: str) -> dict[str, str]:
    """Return the variable that makes Claude Code name *workspace* on each request, which
    a key that belongs to a user, not to one workspace, needs: the one variable a
    :class:`CliRequest` accepts besides the key."""
    return {_CUSTOM_HEADERS: f'{_WORKSPACE_HEADER}{workspace}'}


class CliRequest(BaseModel):
    """Describe one explicitly authorized, unprivileged CLI process.

    Only the selected provider key is accepted in env, plus for Claude Code the workspace
    header of :func:`workspace_env`; with a ``relay`` the key stays on the host, and env holds
    no key. The opt-in acknowledges that the model can read and reuse the key. It reaches the
    CLI in its environment only: argv must not contain it. ``model_dump()``,
    ``model_dump_json()`` and the repr leave env and the relay out, and the message of a
    refused request does not quote its input. That error's ``errors()`` and ``json()`` can
    still hold the input, env included, unless called with ``include_input=False``.
    """

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)
    argv: tuple[str, ...] = Field(min_length=1)
    env: dict[str, str] = Field(repr=False, exclude=True)
    provider: Literal['anthropic', 'openai']
    timeout: float | None = Field(gt=0, allow_inf_nan=False)
    codex_maximum_effort: bool = False
    anthropic_output_tokens: int | None = Field(default=None, gt=0)
    allow_model_credentials: bool = False
    supported_version: str | None = None
    """Exact supported release for agent adapters; None for direct runtime callers. With one, a
    command line that ends with ``--`` and one more word gives the CLI that word on its stdin."""
    relay: HostRelay | None = Field(default=None, repr=False, exclude=True)
    """Keep the key on the host, which forwards the CLI's model calls (deepgym.cli_relay)."""
    first_action: bool = False
    """Set by the session: whether the run is the policy's first action there (see
    :func:`execute_cli`)."""

    @model_validator(mode='after')
    def check_credentials(self) -> CliRequest:
        """Accept exactly the chosen provider key, never arbitrary startup variables, and
        refuse a key with whitespace around it or an argv that holds it. With a relay, accept
        no key, and what :func:`~deepgym.cli_relay.check_relayed` accepts."""
        name = {'anthropic': 'ANTHROPIC_API_KEY', 'openai': 'CODEX_API_KEY'}[self.provider]
        headers = self.env.get(_CUSTOM_HEADERS) if self.provider == 'anthropic' else None
        keys = set() if self.relay else {name}
        allowed = keys if headers is None else {*keys, _CUSTOM_HEADERS}
        if set(self.env) != allowed or not all(self.env[key] for key in keys):
            needed = f'a non-empty {name}' if keys else 'the workspace header, with a host relay'
            raise ValueError(f'CLI env must contain only {needed}')
        # Redaction and the argv rule below look for this exact string: with padding around
        # the key they would miss the key itself.
        if keys and self.env[name] != self.env[name].strip():
            raise ValueError(f'{name} cannot start or end with whitespace')
        if headers is not None and not (
            headers.startswith(_WORKSPACE_HEADER)
            and _WORKSPACE_ID.fullmatch(headers.removeprefix(_WORKSPACE_HEADER))
        ):
            raise ValueError(
                f'{_CUSTOM_HEADERS} may hold only the anthropic-workspace-id header, with an '
                f'id that matches {_WORKSPACE_ID.pattern}'
            )
        if any('\x00' in arg for arg in self.argv):
            raise ValueError('CLI argv cannot contain NUL')
        # Sessions record argv as the action, so no credential can appear there in any form.
        for held, secret in zip(self.env, self.secrets[: len(self.env)], strict=True):
            if redactor([secret], detect=False)(self.argv) != list(self.argv):
                what = 'the workspace id' if held == _CUSTOM_HEADERS else held
                raise ValueError(f'CLI argv cannot contain {what}')
        if self.relay is not None:
            check_relayed(self.relay, self.provider, self.argv)
        return self

    @property
    def secrets(self) -> tuple[str, ...]:
        """The strings refused in argv and redacted from events, output and supervisor
        errors: the key or, with a relay, the host's credentials, and the workspace's id."""
        own = tuple(value.removeprefix(_WORKSPACE_HEADER) for value in self.env.values())
        return own + (self.relay.secrets if self.relay else ())


# What we write must read back. A store reads a trace with pydantic (Trace.model_validate_json),
# whose JSON reader stops at a recursion limit of 200 levels ("recursion limit exceeded",
# pydantic-core 2.50.5), and a trace record holds a CLI event 5 levels down (the trace, its
# steps, the step, its action, the action's events: measured by writing traces of a CLI run
# and reading them back as a store does). An event nested deeper still counts (see
# _read_event), but is not kept as one: its line stays in the output as text.
EVENT_NESTING = 200 - 5
"""How many lists and objects deep a kept CLI event may go (see
:func:`~deepgym.json_walk.nesting`)."""
# Failures of the supervisor's own setup (_cli_worker._supervise), as its error starts. Once the
# policy has acted, its earlier actions can cause even these (a full disk, a process limit).
_SETUP_FAILURES = ('Could not start the isolated provider proxy', 'Could not protect the CLI')
_MALFORMED = 'CLI supervision failed: its status is malformed'
_AWAKE_SLACK_S = 5  # of a gap the supervisor counts, the host's waking time between two polls
# A supervisor writes its status at most 20.5 s after it decides to stop (two 10 s waits and a
# 0.5 s server stop), so a host that really slept reads it within this long of waking.
_WOKE_WITHIN_S = 30

VERSION_SOURCE = 'sandbox CLI --version'
"""Where a CLI step's version comes from, as its observation's metadata says: the supervisor
runs the sandbox CLI's ``--version``."""


class CliExecution(BaseModel):
    """Return protected capture of a CLI process after all agent processes stop."""

    model_config = ConfigDict(frozen=True)
    events: tuple[dict[str, JsonValue], ...]
    output: str
    exit_code: int
    stop_reason: str | None = None
    cli_version: str | None = None
    version_error: str | None = None
    reasoning_effort: str | None = None
    relay_full: bool = False
    """Whether a relayed request had to wait for room (:data:`~deepgym.cli_relay.MAX_IN_FLIGHT`)."""
    first_action: bool = False
    """:attr:`CliRequest.first_action`, as the session set it."""
    plain_events: tuple[dict[str, JsonValue], ...] = Field(default=(), exclude=True, repr=False)
    """The events handed to the observer, in order, with only the run's own secrets redacted;
    unrecorded."""


def without_web_search(request: CliRequest) -> CliRequest:
    """Return *request* with its CLI's web search tool switched off.

    The switch goes last among the options: before the ``--`` that ends them, which also
    closes the list Claude Code's flag takes, or at the end of a command line without one.

    Args:
        request: The CLI process to start.

    Returns:
        The same request with the switch added to its command line.

    Raises:
        IncompatibleTaskError: If the command line does not start the CLI itself (a shell that
            wraps it, say): there the switch would land among the wrapper's arguments.
    """
    command, switch = _WEB_SEARCH_OFF[request.provider]
    argv = request.argv
    if Path(argv[0]).name != command:
        raise IncompatibleTaskError(
            f'Web search cannot be switched off: {argv[0]!r} does not start {command} itself. '
            f'Start {command} directly, or set cli_web_search=True on the environment and '
            'pass the switch in your own command line'
        )
    end = argv.index('--') if '--' in argv else len(argv)
    return request.model_copy(update={'argv': (*argv[:end], *switch, *argv[end:])})


class CliExecutionError(SandboxError):
    """Preserve an observed CLI version when later supervision fails."""

    def __init__(self, message: str, cli_version: str | None) -> None:
        super().__init__(message)
        self.cli_version = cli_version


def execute_cli(
    backend: SandboxBackend, request: CliRequest, on_event: EventObserver
) -> CliExecution:
    """Run a sandbox CLI, poll protected output, and stop on observer or deadline limits.

    Args:
        backend: An isolated SandboxBackend with its exclusive agent UID.
        request: The process and explicit credential-exposure opt-in.
        on_event: Return a stop reason when a parsed JSON stdout event exceeds a budget.

    Returns:
        Captured output and nested events; no parsed command is executed again.

    Raises:
        SandboxError: If opt-in, namespace support, supervision, or cleanup is unavailable.
            A cleanup failure is not raised when an interrupt or the end of the sandbox's
            lifetime ended the run: the run keeps that ending. Raised, its cause is what
            ended the run, or the first cleanup that failed after a run that ended well.
            :class:`SandboxUnreachableError` (no verdict) for a supervision failure only
            when nothing the policy did can be why: one of :data:`_SETUP_FAILURES`, a
            supervisor that did not start or is gone, or a poll the host cannot read, before
            the CLI started, on the policy's first action (:attr:`CliRequest.first_action`).
            A scored :class:`CliExecutionError` for a status the supervisor never writes, a
            poll the host cannot read or a version error once the policy may be why, and a
            ``provider_error`` stop unless the run has no deadline and the host's own clocks
            show it was asleep that long, just before (:data:`_WOKE_WITHIN_S`). Once the run is
            due to stop, at its deadline or a budget, its supervisor has 20 s to stop the CLI:
            a scored :class:`SandboxError` if the host's polls show it did not, and no verdict
            if the sandbox provider lost one of them, which is not sent again then.
        ValueError: If the request changed since it was made and no longer passes
            :meth:`CliRequest.check_credentials`; nothing is staged then.
    """
    # Not at the top: deepgym.agents imports this module.
    from deepgym.agents.versions import SUPPORTED_CLIS, cli_install_command

    # A session checks the request before it records the step; what is staged below is
    # checked again, as it is now.
    backend.check_cli(request)
    deadline = math.inf if request.timeout is None else time.monotonic() + request.timeout
    run = uuid4().hex
    directory, programs = f'/opt/deepgym-staging/cli-{run}', f'/opt/deepgym-cli-{run}'
    worker = f'{directory}/worker.py'
    network = '' if backend.cli_internet else backend._offline
    config = {
        'argv': request.argv,
        'env': {**backend._agent_env, **request.env},
        'image_env': backend.command_env,
        'provider': request.provider,
        'timeout': request.timeout,
        'namespace': shlex.split(network),
        'vm_context': backend.vm_context,
        'prefix': [
            *shlex.split(network + backend._agent_namespace),
            *(
                []
                if backend.vm_context
                else [
                    '/usr/bin/unshare',
                    '--pid',
                    '--fork',
                    '--mount-proc',
                    '--kill-child=KILL',
                    '--',
                    INIT,
                ]
            ),
            *shlex.split(f'{backend._agent_drop} {backend._chdir}'),
        ],
        'uid': backend._agent_uid,
        'cwd': backend.workdir,
        'protect': Path(request.argv[0]).name == _WEB_SEARCH_OFF[request.provider][0],
        'program_dir': programs,
        'supported_version': request.supported_version,
        'install_command': cli_install_command(SUPPORTED_CLIS[request.provider]),
        'codex_maximum_effort': request.codex_maximum_effort,
        'version_env': backend._agent_env,
    }
    if request.provider == 'anthropic':
        if backend.vm_context and backend._agent_uid == 0:
            config['env']['IS_SANDBOX'] = '1'
        # After some refusals Claude Code would ask another model: with this the run ends.
        config['env']['CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK'] = '1'
        if request.anthropic_output_tokens is not None:
            config['env']['CLAUDE_CODE_MAX_OUTPUT_TOKENS'] = str(request.anthropic_output_tokens)
    else:  # Codex logs which model answered (deepgym.cli_codex_log); CodexAgent's argv
        config['env']['RUST_LOG'] = CODEX_LOG  # keeps it from the model's commands
    events: list[dict[str, JsonValue]] = []
    observed: list[dict[str, JsonValue]] = []  # every event the observer gets, kept or not
    observed_raw: list[JsonValue] = []
    kept_at: set[int] = set()  # which of them are kept
    chunks: list[str] = []
    pending = ''
    decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
    offset = 0
    reason = None
    status = None
    launch_attempted = False
    cleanup_deadline = deadline + 20
    ended: BaseException | None = None
    forwarder = None
    hid: set[Found] = set()  # what the run's copies hide, however it ends (see hand_over)

    def secrets() -> tuple[str, ...]:  # as they are now: the relay can read its own again
        return (*request.secrets, *(forwarder.secrets if forwarder else ()))

    # One per set of secrets, so it reuses its automata; hide_found says why not again.
    scrub_for = functools.cache(functools.partial(redactor, again=False))
    try:
        _checked(backend, f'mkdir -m 700 {directory}')
        backend._sandbox.upload(_WORKER.read_bytes(), worker)
        for staged in (_PROTECT, _SEALED_PATH) if config['protect'] else ():
            backend._sandbox.upload(staged.read_bytes(), f'{directory}/{staged.name}')
        if request.timeout is not None:
            config['timeout'] = deadline - time.monotonic()
        if config['timeout'] is not None and config['timeout'] <= 0:
            return CliExecution(events=(), output='', exit_code=-1, stop_reason='time_budget')
        if request.relay is not None:  # the host forwards the CLI's model calls
            forwarder = Forwarder(
                request.relay, backend, directory, config, first_action=request.first_action
            )
        backend._sandbox.upload(json.dumps(config).encode(), f'{directory}/request.json')
        launch_attempted = True
        started = False  # once a poll saw the CLI started: the sandbox can hide that later

        def acted() -> bool:  # the policy may be why the run fails: it is not ours (see Raises)
            return started or not request.first_action

        drift, woke = time.time() - time.monotonic(), -math.inf  # drift grows only in host sleep
        _start(backend, worker, directory, acted())
        while status is None:
            if reason is None and time.monotonic() >= deadline:
                reason = 'time_budget'
                _request_stop(backend, directory, reason)
            resend_until = deadline if reason is None else -math.inf  # see Raises
            try:
                packet = _poll(
                    backend, directory, offset, forwarder.part() if forwarder else '', resend_until
                )
            except ValueError as exc:  # no poll prints that (see _poll)
                if acted():
                    raise CliExecutionError(_MALFORMED, None) from exc
                raise SandboxUnreachableError('The CLI supervisor poll could not be read') from exc
            started = started or packet['started'] or bool(packet['data'])  # output: it started
            if started:
                backend._sandbox.policy_ran = True
            if not _well_formed(packet['status']):
                # Read in the sandbox. A supervision failure none of _SETUP_FAILURES names is
                # one the policy may be why, so it is scored (see Raises).
                raise CliExecutionError(_MALFORMED, None)
            raw = base64.b64decode(packet['data'])
            offset += len(raw)
            text = decoder.decode(raw, final=packet['status'] is not None)
            chunks.append(text)
            pending += text
            status = packet['status']
            lines = pending.split('\n')
            pending = lines.pop()
            if status is not None and pending:
                lines.append(pending)
                pending = ''
            for line in lines:
                read = _read_event(line)
                if read is None:
                    continue  # it stays in the output, as text
                event, kept = read
                (clean,) = redact_json([event], scrub_for(secrets()))
                if kept:
                    kept_at.add(len(observed))
                    events.append(clean)
                observed.append(clean)
                observed_raw.append(event)
                observed_reason = on_event(clean)
                if reason is None and observed_reason:
                    reason = observed_reason
                    cleanup_deadline = min(cleanup_deadline, time.monotonic() + 20)
                    _request_stop(backend, directory, reason)
            if forwarder is not None:  # a relay failure ends the run once its output is kept
                forwarder.take(packet['relay'])
            if status is None and not packet['alive']:
                # No later poll changes this, so the run ends here. Before the CLI started, on the
                # policy's first action, it is ours; otherwise the policy may be why (memory, disk).
                when = 'after' if started else 'before'
                died = f'The CLI supervisor died {when} it started the CLI'
                raise (SandboxError if acted() else SandboxUnreachableError)(died)
            if time.monotonic() > cleanup_deadline:
                raise SandboxError('CLI supervisor did not finish before its cleanup deadline')
            drift, before = time.time() - time.monotonic(), drift
            if drift - before >= UNPOLLED_S - _AWAKE_SLACK_S:  # it slept that long, calls included
                woke = time.monotonic()
            if status is None:
                time.sleep(0.1)
        if status.get('error'):
            failed = f'CLI supervision failed: {redact_text(status["error"], secrets())}'
            if status['error'].startswith(_SETUP_FAILURES) and not acted():
                raise SandboxUnreachableError(failed)
            raise CliExecutionError(failed, status.get('cli_version'))
        if backend.vm_context and status.get('tree_stopped') is not True:
            raise CliExecutionError(
                'CLI process tree cleanup was not confirmed', status.get('cli_version')
            )
        # A version error, found before the CLI starts, holds only if nothing the policy did can be
        # why, or if the deadline stopped the check. Of stops the host did not ask for only the
        # supervisor's own hold, and provider_error only on a run with no deadline, read within
        # _WOKE_WITHIN_S of the host's own clocks showing it was asleep that long.
        version_error, stop = status.get('version_error'), reason or status.get('stop_reason')
        if version_error and stop != 'time_budget' and acted():
            failed = redact_text(version_error, secrets())
            raise CliExecutionError(f'CLI supervision failed: {failed}', status.get('cli_version'))
        unasked = None if reason else status.get('stop_reason')
        if unasked not in (None, 'time_budget', 'output_limit', 'provider_error') or (
            unasked == 'provider_error' and request.timeout is not None
        ):
            raise CliExecutionError(_MALFORMED, None)
        if unasked == 'provider_error' and time.monotonic() - woke > _WOKE_WITHIN_S:
            raise CliExecutionError('CLI supervision failed: the host was not asleep', None)
        output, found = redact_run(observed, observed_raw, kept_at, secrets(), ''.join(chunks))
        hid.update(found)
        return CliExecution(
            events=tuple(events),
            output=output,
            exit_code=status['exit_code'],
            stop_reason=reason or _known(status['stop_reason'], TERMINATION_WORDS),
            cli_version=status.get('cli_version'),
            version_error=status.get('version_error'),
            reasoning_effort=_known(status.get('reasoning_effort'), REASONING_EFFORTS),
            relay_full=forwarder is not None and forwarder.full,
            first_action=request.first_action,
            plain_events=tuple(redact_json(observed_raw, redactor(secrets(), detect=False))),
        )
    except BaseException as exc:
        ended = exc  # nothing else before _stored: a line here that raised would skip its backstop
        hid.update(_stored(observed, observed_raw, kept_at, secrets, chunks, status))
        raise
    finally:
        hand_over({*secrets(), *hid})
        failures: dict[str, Exception] = {}
        try:
            # Setup descendants also need teardown when staging exhausts the deadline.
            backend.stop_agent()
        except Exception as exc:
            failures['Agent containment cleanup'] = exc
        if launch_attempted and status is None:
            try:
                _request_stop(backend, directory, 'cancelled')
                for _ in range(100):
                    packet = _poll(backend, directory, offset, '', -math.inf)  # sent once
                    # A supervisor that is gone has nothing left to acknowledge.
                    if packet['status'] is not None or not packet['alive']:
                        break
                    time.sleep(0.1)
                else:
                    raise SandboxError('CLI supervisor cleanup was not acknowledged')
            except Exception as exc:
                failures['CLI transport cleanup'] = exc
        if forwarder is not None:  # before the folder goes, so no late frame lands in it
            forwarder.close()
        try:
            unmount = f'umount -l {directory}/relay 2>/dev/null; ' if forwarder else ''
            _checked(backend, f'{unmount}rm -rf -- {directory} {programs}')
        except Exception as exc:
            failures['CLI credential staging cleanup'] = exc
        try:
            summary = '; '.join(
                f'{what} failed: {type(exc).__name__}' for what, exc in failures.items()
            )
            if failures and ended is not None and not isinstance(ended, Exception):
                # An interrupt on the host is the caller's to see: an error raised here would
                # take its place and be graded as the run's own ending.
                logger.warning('Interrupted CLI run on %s: %s', backend.sandbox_id, summary)
            # A sandbox retired at the end of its lifetime answers nothing, cleanup included:
            # the run keeps that ending, which the lifetime rule reads as it is.
            elif failures and not isinstance(ended, SandboxExpiredError):
                # What ended the run stays the cause: it, not the cleanup, decides the verdict.
                # A run that ended as it should is decided by the first cleanup that failed,
                # so a provider outage there has no verdict (see Session.finalize_cli).
                # The ending's own text comes first: a cleanup that failed in the same outage
                # must not hide it.
                said = str(ended or '')
                message = f'{said}\n{summary}' if said else summary
                raise CliExecutionError(message, (status or {}).get('cli_version')) from (
                    ended or next(iter(failures.values()))
                )
        finally:
            # An error holds this frame. Left in a name or in failures here it would hold
            # itself, and with it the caller's session, until a garbage collection.
            ended = None
            failures.clear()


_STATUS_TEXTS = ('error', 'cli_version', 'version_error')
"""The status fields read as they are, so text or None. Its stop reason and effort are read
only when they are known words (see :func:`_known`)."""


def _well_formed(status: object) -> bool:
    """Whether a poll's *status*, read in the sandbox, is what the supervisor writes: None
    while the CLI runs, then a dict with an integer ``exit_code`` (a bool is not one), a
    ``stop_reason`` and :data:`_STATUS_TEXTS`."""
    return status is None or (
        isinstance(status, dict)
        and type(status.get('exit_code')) is int
        and 'stop_reason' in status
        and all(isinstance(status.get(name), str | None) for name in _STATUS_TEXTS)
    )


def _stored(
    observed: list[dict[str, JsonValue]],
    observed_raw: list[JsonValue],
    kept_at: set[int],
    secrets: Callable[[], tuple[str, ...]],
    chunks: list[str],
    status: object,
) -> frozenset[Found]:
    """Redact a failed run's events in place, as a run that ends well has them, with what the
    supervisor reported read too, and return every value hidden. It fails closed: if anything
    here fails, every text of the events is hidden instead, so none is stored half redacted."""
    try:
        error = status.get('error') if isinstance(status, dict) else None
        printed = ''.join(chunks) if error is None else f'{"".join(chunks)}\n{error}'
        return redact_run(observed, observed_raw, kept_at, secrets(), printed)[1]
    except BaseException as failed:
        logger.warning('CLI redaction failed (%s): all events hidden', type(failed).__name__)
        overwrite(observed, observed, lambda: MARK)
        if isinstance(failed, Exception):
            return frozenset()
        raise


def _start(backend: SandboxBackend, worker: str, directory: str, acted: bool) -> None:
    """Launch the supervisor: back once it holds its lock and runs on in its own session.

    Raises:
        SandboxError: If the launcher failed, with what it printed, or did not return in time.
            The host saw no CLI start, so unless the policy *acted* in an earlier step (which
            can fill the disk, say), the policy cannot be why: then it is a
            :class:`SandboxUnreachableError`, no verdict.
    """
    errors = f'{directory}/launch.err'
    try:
        result = backend.exec_trusted(
            f'python3 -I {worker} supervise {directory} </dev/null >/dev/null 2>{errors}'
            f' || {{ cat {errors}; exit 1; }}',
            30,
        )
    except SandboxTimeoutError as exc:
        result = ExecResult(-1, str(exc))
    if result.exit_code:
        failed = f'The CLI supervisor did not start: {result.output}'
        raise (SandboxError if acted else SandboxUnreachableError)(failed)


def _checked(backend: SandboxBackend, command: str) -> str:
    result = backend.exec_trusted(command, 30)
    if result.exit_code:
        raise SandboxError(f'CLI supervisor operation failed: {result.output}')
    return result.output


def _read_event(line: str) -> tuple[dict[str, JsonValue], bool] | None:
    """Return the event *line* holds (see :func:`~deepgym.json_reading.whole_characters`)
    and whether it is kept as one; None when it holds none.

    Every event counts for turns, cost, the models that answered and the first output,
    however deep it nests. One nested deeper than :data:`EVENT_NESTING` comes back with
    those parts cut (see :func:`~deepgym.json_reading.read_json_cut`) and is not kept: its
    line stays in the output as text.
    """
    try:
        event = read_json(line)
        kept = nesting(event) <= EVENT_NESTING
    except ValueError:  # not JSON, or nested deeper than Python reads
        event, kept = None, False
    if not kept:
        try:
            event = read_json_cut(line, EVENT_NESTING)
        except ValueError:
            return None
    return (whole_characters(event, line), kept) if isinstance(event, dict) else None


def _known(value: object, allowed: Collection[str]) -> str | None:
    """*value*, read from the supervisor's status in the sandbox, when it is one of *allowed*;
    else None, so no other text reaches a step's record."""
    return value if isinstance(value, str) and value in allowed else None


def _request_stop(backend: SandboxBackend, directory: str, reason: str) -> None:
    script = f'from pathlib import Path; Path({directory + "/stop"!r}).write_text({reason!r})'
    _checked(backend, f'python3 -I -c {shlex.quote(script)}')


def _poll(
    backend: SandboxBackend,
    directory: str,
    offset: int,
    relay: str = '',
    resend_until: float = math.inf,
) -> dict:
    """Read the run's state and output from *offset*, and run *relay*, the host relay's part
    of the poll (:meth:`~deepgym.cli_relay.Forwarder.part`): what it prints is ``relay``. A
    poll, with that part or without, does the same when it runs twice, so one the sandbox
    provider loses is sent again, though not after *resend_until* (see
    :func:`~deepgym.cli_relay_retry.again`). A run due to stop sends it once, and so does the
    cleanup of a run that did not finish, as every other call, so a run stopped with Ctrl-C,
    say, ends at once.

    Raises:
        ValueError: If what came back is not what :data:`_POLL` and *relay* print: a line of
            JSON with :data:`_PACKET`, the output in base64, then the relay's line. Only root
            in the sandbox (a python3 replaced, say) or a provider that garbled it makes that.
    """
    command = f'python3 -I -c {shlex.quote(_POLL + relay)} {shlex.quote(directory)} {offset}'
    poll = functools.partial(_checked, backend, command)
    state, *part = again('the poll', poll, until=resend_until).splitlines()
    read = read_json_whole(state)  # a status text can hold half a character
    if not (isinstance(read, dict) and read.keys() == _PACKET and isinstance(read['data'], str)):
        raise ValueError('A CLI supervisor poll printed no packet')
    base64.b64decode(read['data'], validate=True)
    if len(part) != (1 if relay else 0):
        raise ValueError(f'A CLI supervisor poll printed {len(part)} lines after its packet')
    return {**read, **({'relay': read_answer(part[0])} if part else {})}
