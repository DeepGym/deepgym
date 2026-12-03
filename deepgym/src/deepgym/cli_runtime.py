"""Supervise opt-in CLI agents inside an isolated sandbox network namespace.

Phase 1 exposes the real provider API key to the model and its subprocesses. The
CONNECT proxy limits destination host and port, not HTTPS routes, account spending,
or request contents. Provider-reported usage is untrusted and delayed; the later
key-injecting relay can replace this transport without changing Session.run_cli.
"""

from __future__ import annotations

import base64
import codecs
import json
import math
import shlex
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from deepgym._cli_worker import PROVIDER_HOSTS
from deepgym.exceptions import (
    ActionError,
    SandboxError,
    SandboxExpiredError,
    SandboxUnreachableError,
)
from deepgym.redaction import Scrub, redact_json, redact_output, redact_text, redactor

if TYPE_CHECKING:
    from deepgym.session import SandboxBackend

EventObserver = Callable[[dict[str, JsonValue]], str | None]
_WORKER = Path(__file__).with_name('_cli_worker.py')
CLI_EGRESS_HOSTS: tuple[str, ...] = tuple(PROVIDER_HOSTS.values())
"""Every host a CLI agent's transport connects to: what a provider that allowlists egress
(Modal, E2B) lets a session's sandbox reach when its environment sets ``cli_provider_egress``."""

# Each CLI's command, and what starts it without its web search tool. The provider runs
# that tool, so a search leaves the sandbox whatever its network rule says.
_WEB_SEARCH_OFF = {
    'anthropic': ('claude', ('--disallowedTools', 'WebSearch')),
    'openai': ('codex', ('--config', 'web_search="disabled"')),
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


class CliRequest(BaseModel):
    """Describe one explicitly authorized, unprivileged CLI process.

    Only the selected provider key is accepted in env. The opt-in acknowledges that
    the model can read and reuse it. argv must contain no credentials.
    """

    model_config = ConfigDict(frozen=True)
    argv: tuple[str, ...] = Field(min_length=1)
    env: dict[str, str] = Field(repr=False)
    provider: Literal['anthropic', 'openai']
    timeout: float | None = Field(gt=0, allow_inf_nan=False)
    codex_maximum_effort: bool = False
    anthropic_output_tokens: int | None = Field(default=None, gt=0)
    allow_model_credentials: bool = False
    supported_version: str | None = None
    """Exact supported release for agent adapters; None for direct runtime callers."""

    @model_validator(mode='after')
    def check_credentials(self) -> CliRequest:
        """Accept exactly the chosen provider key; never arbitrary startup variables."""
        name = {'anthropic': 'ANTHROPIC_API_KEY', 'openai': 'CODEX_API_KEY'}[self.provider]
        if set(self.env) != {name} or not self.env[name]:
            raise ValueError(f'CLI env must contain only a non-empty {name}')
        if any('\x00' in arg for arg in self.argv):
            raise ValueError('CLI argv cannot contain NUL')
        # Sessions record argv as the action, so the key cannot appear there in any form.
        if redactor(self.env.values(), detect=False)(self.argv) != list(self.argv):
            raise ValueError(f'CLI argv cannot contain {name}')
        return self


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


def without_web_search(request: CliRequest) -> CliRequest:
    """Return *request* with its CLI's web search tool switched off.

    The switch goes last among the options: before the ``--`` that ends them, which also
    closes the list Claude Code's flag takes, or at the end of a command line without one.

    Args:
        request: The CLI process to start.

    Returns:
        The same request with the switch added to its command line.

    Raises:
        ActionError: If the command line does not start the CLI itself (a shell that wraps
            it, say): there the switch would land among the wrapper's arguments.
    """
    command, switch = _WEB_SEARCH_OFF[request.provider]
    argv = request.argv
    if Path(argv[0]).name != command:
        raise ActionError(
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
    """
    if not request.allow_model_credentials:
        raise SandboxError(
            'CLI agents require allow_model_credentials=True: the key is model-readable'
        )
    if not backend._offline or not backend._agent_namespace:
        raise SandboxError('CLI egress needs a retained isolated namespace and provider egress')
    deadline = math.inf if request.timeout is None else time.monotonic() + request.timeout
    directory = f'/opt/deepgym-staging/cli-{uuid4().hex}'
    worker = f'{directory}/worker.py'
    config = {
        'argv': request.argv,
        'env': {**backend._agent_env, **request.env},
        'provider': request.provider,
        'timeout': request.timeout,
        'namespace': shlex.split(backend._offline),
        'prefix': [
            *shlex.split(backend._offline + backend._agent_namespace),
            '/usr/bin/unshare',
            '--pid',
            '--fork',
            '--mount-proc',
            '--kill-child=KILL',
            '--',
            *shlex.split(f'{backend._agent_drop} {backend._chdir}'),
        ],
        'uid': backend._agent_uid,
        'cwd': backend.workdir,
        'supported_version': request.supported_version,
        'codex_maximum_effort': request.codex_maximum_effort,
        'version_env': backend._agent_env,
    }
    if request.provider == 'anthropic' and request.anthropic_output_tokens is not None:
        config['env']['CLAUDE_CODE_MAX_OUTPUT_TOKENS'] = str(request.anthropic_output_tokens)
    events: list[dict[str, JsonValue]] = []
    raw_events: list[JsonValue] = []
    secrets = tuple(request.env.values())
    scrub = redactor(secrets)
    chunks: list[str] = []
    pending = ''
    decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
    offset = 0
    reason = None
    status = None
    launch_attempted = False
    cleanup_deadline = deadline + 20
    ended: BaseException | None = None
    try:
        _checked(backend, f'mkdir -m 700 {directory}')
        backend._sandbox.upload(_WORKER.read_bytes(), worker)
        if request.timeout is not None:
            config['timeout'] = deadline - time.monotonic()
        if config['timeout'] is not None and config['timeout'] <= 0:
            return CliExecution(events=(), output='', exit_code=-1, stop_reason='time_budget')
        backend._sandbox.upload(json.dumps(config).encode(), f'{directory}/request.json')
        launch_attempted = True
        _start(backend, worker, directory)
        while status is None:
            if reason is None and time.monotonic() >= deadline:
                reason = 'time_budget'
                _request_stop(backend, directory, reason)
            packet = _poll(backend, directory, offset)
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
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if isinstance(event, dict):
                    (clean,) = redact_json([event], scrub)
                    raw_events.append(event)
                    events.append(clean)
                    observed_reason = on_event(clean)
                    if reason is None and observed_reason:
                        reason = observed_reason
                        cleanup_deadline = min(cleanup_deadline, time.monotonic() + 20)
                        _request_stop(backend, directory, reason)
            if status is None and not packet['alive']:
                # No later poll can change this, so the run ends here, deadline or not.
                # Before the CLI was started the policy had not acted: the failure is
                # ours. After that the policy may be why (memory, disk), so it is scored.
                if packet['started']:
                    raise SandboxError('The CLI supervisor died after it started the CLI')
                raise SandboxUnreachableError('The CLI supervisor died before it started the CLI')
            if time.monotonic() > cleanup_deadline:
                raise SandboxError('CLI supervisor did not finish before its cleanup deadline')
            if status is None:
                time.sleep(0.1)
        if status.get('error'):
            raise CliExecutionError(
                f'CLI supervision failed: {redact_text(status["error"], secrets)}',
                status.get('cli_version'),
            )
        _redact_across(events, raw_events, scrub)
        return CliExecution(
            events=tuple(events),
            output=redact_output(''.join(chunks), scrub),
            exit_code=status['exit_code'],
            stop_reason=reason or status['stop_reason'],
            cli_version=status.get('cli_version'),
            version_error=status.get('version_error'),
            reasoning_effort=status.get('reasoning_effort'),
        )
    except BaseException as exc:
        ended = exc
        _redact_across(events, raw_events, scrub)  # A failed session stores what it observed.
        raise
    finally:
        failures = []
        try:
            # Setup descendants also need teardown when staging exhausts the deadline.
            backend.stop_agent()
        except Exception as exc:
            failures.append(f'Agent containment cleanup failed: {type(exc).__name__}')
        if launch_attempted and status is None:
            try:
                _request_stop(backend, directory, 'cancelled')
                for _ in range(100):
                    packet = _poll(backend, directory, offset)
                    # A supervisor that is gone has nothing left to acknowledge.
                    if packet['status'] is not None or not packet['alive']:
                        break
                    time.sleep(0.1)
                else:
                    raise SandboxError('CLI supervisor cleanup was not acknowledged')
            except Exception as exc:
                failures.append(f'CLI transport cleanup failed: {type(exc).__name__}')
        try:
            _checked(backend, f'rm -rf -- {directory}')
        except Exception as exc:
            failures.append(f'CLI credential staging cleanup failed: {type(exc).__name__}')
        try:
            # A sandbox retired at the end of its lifetime answers nothing, cleanup included:
            # the run keeps that ending, which the lifetime rule reads as it is.
            if failures and not isinstance(ended, SandboxExpiredError):
                # What ended the run stays the cause: it, not the cleanup, decides the verdict.
                raise CliExecutionError(
                    '; '.join(failures), (status or {}).get('cli_version')
                ) from ended
        finally:
            # An error holds this frame. Left in a name here it would hold itself, and with
            # it the caller's session, until a garbage collection.
            ended = None


def _start(backend: SandboxBackend, worker: str, directory: str) -> None:
    """Launch the supervisor: back once it holds its lock and runs on in its own session.

    Raises:
        SandboxUnreachableError: If the launcher failed, with what it printed. It fails
            before the supervisor exists, so no CLI ran and the policy cannot be why.
    """
    errors = f'{directory}/launch.err'
    result = backend.exec_trusted(
        f'python3 -I {worker} supervise {directory} </dev/null >/dev/null 2>{errors}'
        f' || {{ cat {errors}; exit 1; }}',
        30,
    )
    if result.exit_code:
        raise SandboxUnreachableError(f'The CLI supervisor did not start: {result.output}')


def _checked(backend: SandboxBackend, command: str) -> str:
    result = backend.exec_trusted(command, 30)
    if result.exit_code:
        raise SandboxError(f'CLI supervisor operation failed: {result.output}')
    return result.output


def _redact_across(
    events: list[dict[str, JsonValue]], raw_events: list[JsonValue], scrub: Scrub
) -> None:
    """Redact *events* again from their raw text read as one stream, so a value found in one
    event is hidden in all of them. In place: observers keep these same dicts."""
    for event, clean in zip(events, redact_json(raw_events, scrub), strict=True):
        if clean != event:
            event.clear()
            event.update(clean)


def _request_stop(backend: SandboxBackend, directory: str, reason: str) -> None:
    script = f'from pathlib import Path; Path({directory + "/stop"!r}).write_text({reason!r})'
    _checked(backend, f'python3 -I -c {shlex.quote(script)}')


def _poll(backend: SandboxBackend, directory: str, offset: int) -> dict:
    command = f'python3 -I -c {shlex.quote(_POLL)} {shlex.quote(directory)} {offset}'
    return json.loads(_checked(backend, command))
