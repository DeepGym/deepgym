"""Offline checks for CLI supervision, retained isolation and root service ordering."""

import base64
import errno
import fcntl
import gc
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
import weakref
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from urllib.request import proxy_bypass_environment

import pytest
from pydantic import ValidationError

from deepgym import _cli_worker, cli_runtime
from deepgym.agents.base import Budget
from deepgym.agents.cli import ClaudeCodeAgent, CodexAgent
from deepgym.agents.versions import SUPPORTED_CLIS
from deepgym.cli_runtime import CliExecution, CliRequest
from deepgym.exceptions import (
    ActionError,
    IncompatibleTaskError,
    SandboxError,
    SandboxExpiredError,
    SandboxUnreachableError,
    VerifierError,
)
from deepgym.models import Action, MultiTurnEnvironment
from deepgym.sandboxes import ExecResult, SandboxTimeoutError
from deepgym.session import LocalBackend, SandboxBackend, Session
from tests.test_sandboxes import _USERS, FakeSandbox, provider_box


def request(**changes: object) -> CliRequest:
    return CliRequest(
        **{
            'argv': ('claude', '-p', 'task'),
            'env': {'ANTHROPIC_API_KEY': 'test-key'},
            'provider': 'anthropic',
            'timeout': 5,
            'allow_model_credentials': True,
            **changes,
        }
    )


def test_cli_refuses_unacknowledged_key_exposure() -> None:
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    with pytest.raises(SandboxError, match='model-readable'):
        backend.run_cli(request(allow_model_credentials=False), lambda event: None)


def test_cli_refuses_to_remove_namespace_for_provider_egress() -> None:
    backend = SandboxBackend(FakeSandbox(True, [_USERS]))
    with pytest.raises(SandboxError, match='retained isolated namespace'):
        backend.run_cli(request(), lambda event: None)


@pytest.mark.parametrize('provider', ['e2b', 'modal'])
def test_cli_runs_on_a_provider_that_allowlists_the_model_api_hosts(monkeypatch, provider) -> None:
    box, fake, created = provider_box(monkeypatch, provider, cli_runtime.CLI_EGRESS_HOSTS)
    uploads = {}
    monkeypatch.setattr(fake, 'upload', lambda content, path: uploads.update({path: content}))
    packet = {'data': '', 'status': {'exit_code': 0, 'stop_reason': None}, 'started': True}
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: packet)

    result = SandboxBackend(box).run_cli(request(), lambda event: None)

    assert result.exit_code == 0
    assert 'api.anthropic.com' in str(created) and 'api.openai.com' in str(created)
    config = json.loads(
        next(value for key, value in uploads.items() if key.endswith('request.json'))
    )
    # The provider lets the sandbox out; the agent and its bridge still run with loopback only.
    assert config['namespace'] == ['/usr/bin/nsenter', '--net=/opt/deepgym-netns', '--']
    assert '--net=/opt/deepgym-netns' in config['prefix']


@pytest.mark.parametrize('provider', ['e2b', 'modal'])
def test_cli_is_refused_on_a_provider_sandbox_opened_without_egress(monkeypatch, provider) -> None:
    box, _, _ = provider_box(monkeypatch, provider)
    with pytest.raises(SandboxError, match='retained isolated namespace'):
        SandboxBackend(box).run_cli(request(), lambda event: None)


@pytest.mark.parametrize(
    'env',
    [
        {'ANTHROPIC_API_KEY': 'key', 'LD_PRELOAD': '/tmp/evil.so'},
        {'OPENAI_API_KEY': 'key'},
        {'ANTHROPIC_API_KEY': ''},
        {'ANTHROPIC_API_KEY': 'key', 'E2B_API_KEY': 'infrastructure'},
        {'ANTHROPIC_API_KEY': 'key', 'DAYTONA_API_KEY': 'infrastructure'},
    ],
)
def test_only_selected_provider_credential_is_injected(env: dict[str, str]) -> None:
    with pytest.raises(ValidationError, match='only a non-empty'):
        request(env=env)


@pytest.mark.parametrize('padded', ['test-key\n', 'test-key ', 'test-key\r\n', ' test-key'])
def test_a_key_with_whitespace_around_it_is_refused(padded: str) -> None:
    # Redaction and the argv rule look for the exact string: both would miss the key itself.
    with pytest.raises(ValidationError, match='cannot start or end with whitespace'):
        request(env={'ANTHROPIC_API_KEY': padded})


def test_only_claude_code_takes_the_workspace_header() -> None:
    workspace = cli_runtime.workspace_env('wrkspc_01')
    assert workspace == {'ANTHROPIC_CUSTOM_HEADERS': 'anthropic-workspace-id: wrkspc_01'}
    assert request(env={'ANTHROPIC_API_KEY': 'key', **workspace}).secrets == ('key', 'wrkspc_01')
    with pytest.raises(ValidationError, match='only a non-empty CODEX_API_KEY'):
        request(provider='openai', argv=('codex',), env={'CODEX_API_KEY': 'key', **workspace})


@pytest.mark.parametrize(
    'headers',
    [
        'x-api-key: another-key',
        'anthropic-workspace-id: wrkspc_01\nx-injected: 1',
        'anthropic-workspace-id: wrkspc_01\r\nanthropic-beta: anything',
        'anthropic-workspace-id: wrkspc_01\ranthropic-beta: anything',
        'anthropic-workspace-id: wrkspc_01 anthropic-beta: anything',
        'anthropic-workspace-id: ',
        'anthropic-workspace-id:wrkspc_01',
    ],
)
def test_the_workspace_header_is_the_only_header_accepted(headers: str) -> None:
    with pytest.raises(ValidationError, match='only the anthropic-workspace-id header'):
        request(env={'ANTHROPIC_API_KEY': 'key', 'ANTHROPIC_CUSTOM_HEADERS': headers})


def test_a_workspace_id_under_8_characters_is_refused() -> None:
    # The id is redacted, and refused in argv, as a substring: 'e' is in 'claude' and 'type'.
    for short in ('e', 'wrkspc_'):
        with pytest.raises(ValidationError, match='an id that matches'):
            request(env={'ANTHROPIC_API_KEY': 'key', **cli_runtime.workspace_env(short)})
    request(env={'ANTHROPIC_API_KEY': 'key', **cli_runtime.workspace_env('wrkspc_0')})


def test_a_request_never_shows_its_key() -> None:
    env = {'ANTHROPIC_API_KEY': 'sk-secret', **cli_runtime.workspace_env('wrkspc_01')}
    made = request(env=env)
    for shown in (repr(made), str(made), made.model_dump_json(), str(made.model_dump())):
        assert 'sk-secret' not in shown
        assert 'wrkspc_01' not in shown
    # A refused request doesn't quote its input, which holds the key. Looking for the key is
    # not enough: pydantic quotes an input with its middle cut out, and the key is there.
    found = {'use sk-secret': 'ANTHROPIC_API_KEY', 'for wrkspc_01': 'the workspace id'}
    for task, held in found.items():
        with pytest.raises(ValidationError, match=f'argv cannot contain {held}') as refused:
            request(argv=('claude', '-p', task), env=env)
        for shown in (str(refused.value), repr(refused.value)):
            assert 'sk-secret' not in shown
            assert 'input_value' not in shown


@pytest.mark.parametrize(
    'address', ['127.0.0.1', '169.254.169.254', '10.0.0.1', '::1', '224.0.0.1']
)
def test_provider_dns_cannot_open_toolbox_or_metadata(monkeypatch, address: str) -> None:
    monkeypatch.setattr(
        socket,
        'getaddrinfo',
        lambda *args, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, '', (address, 443))],
    )
    with pytest.raises(ValueError, match='non-public'):
        _cli_worker.public_addresses('api.anthropic.com')


def test_provider_connect_uses_the_validated_numeric_address(monkeypatch) -> None:
    monkeypatch.setattr(
        socket,
        'getaddrinfo',
        lambda *args, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, '', ('1.1.1.1', 443))],
    )
    assert _cli_worker.public_addresses('api.anthropic.com') == [(socket.AF_INET, ('1.1.1.1', 443))]


@pytest.mark.parametrize('target', ['127.0.0.1:3000', 'api.openai.com:443', 'api.anthropic.com:80'])
def test_connect_rejects_every_other_destination(target: str) -> None:
    class Connection:
        def __init__(self) -> None:
            self.incoming = bytearray(f'CONNECT {target} HTTP/1.1\r\n\r\n'.encode())
            self.sent = b''

        def settimeout(self, timeout: float) -> None:
            pass

        def recv(self, amount: int) -> bytes:
            result = bytes(self.incoming[:amount])
            del self.incoming[:amount]
            return result

        def sendall(self, data: bytes) -> None:
            self.sent += data

    connection = Connection()
    _cli_worker._proxy_handler('api.anthropic.com')(connection, None, None)
    assert connection.sent.startswith(b'HTTP/1.1 403')


def test_cli_supervisor_retains_namespace_and_collects_events_once(monkeypatch) -> None:
    box = FakeSandbox(False, [_USERS])
    uploads = {}
    monkeypatch.setattr(box, 'upload', lambda content, path: uploads.update({path: content}))
    backend = SandboxBackend(box)
    packet = {
        'data': base64.b64encode(b'{"type":"assistant"}\nDONE\n').decode(),
        'status': {'exit_code': 0, 'stop_reason': None},
        'started': True,
    }
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: packet)
    observed = []
    result = backend.run_cli(request(), lambda event: observed.append(event))
    config = json.loads(
        next(value for key, value in uploads.items() if key.endswith('request.json'))
    )
    assert config['namespace'] == ['/usr/bin/nsenter', '--net=/opt/deepgym-netns', '--']
    assert '--reuid=997' in config['prefix']
    assert '--no-new-privs' in config['prefix']
    assert config['prefix'].index('/usr/bin/unshare') < config['prefix'].index('--reuid=997')
    assert ['--pid', '--fork', '--mount-proc'] == config['prefix'][
        config['prefix'].index('/usr/bin/unshare') + 1 : config['prefix'].index('/usr/bin/unshare')
        + 4
    ]
    assert '--pid=/opt/deepgym-staging/agent-processes/pid' in config['prefix']
    # Back in the work directory once inside the mount namespace, which moved it to the root,
    # as the agent.
    assert config['prefix'][-2:] == ['/usr/bin/env', '--chdir=/tmp/deepgym']
    assert config['prefix'].index('--reuid=997') < config['prefix'].index('--chdir=/tmp/deepgym')
    assert config['env']['ANTHROPIC_API_KEY'] == 'test-key'
    assert observed == [{'type': 'assistant'}]
    assert result.events == ({'type': 'assistant'},)
    assert result.stop_reason is None
    assert 'DONE' in result.output
    assert all('test-key' not in command for command in box.commands)
    assert any('rm -rf' in command for command in box.commands)
    assert any('control.py stop' in command for command in box.commands)


def test_the_key_enters_the_sandbox_in_one_staged_file_and_no_other_host_key_does(
    monkeypatch,
) -> None:
    others = {
        'DAYTONA_API_KEY': 'daytona-infrastructure-key',
        'E2B_API_KEY': 'e2b-infrastructure-key',
        'MODAL_TOKEN_SECRET': 'modal-infrastructure-key',
        'OPENAI_API_KEY': 'other-provider-key',
    }
    for name, value in others.items():
        monkeypatch.setenv(name, value)
    box = FakeSandbox(False, [_USERS])
    sent: list[str] = []
    uploads: dict[str, bytes] = {}
    run = box.exec

    def record(command: str, **options: object) -> ExecResult:
        sent.append(f'{command} {options}')
        return run(command, **options)

    monkeypatch.setattr(box, 'exec', record)
    monkeypatch.setattr(box, 'upload', lambda content, path: uploads.update({path: content}))
    backend = SandboxBackend(box)
    packet = {'data': '', 'status': {'exit_code': 0, 'stop_reason': None}, 'started': True}
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: packet)
    backend.run_cli(request(), lambda event: None)

    (staged,) = [path for path, content in uploads.items() if b'test-key' in content]
    # Root's staging folder, outside the work directory and the agent's home.
    assert re.fullmatch(r'/opt/deepgym-staging/cli-[0-9a-f]{32}/request\.json', staged)
    # The last is a fixed switch, not a value of the host's: see the test below.
    assert set(json.loads(uploads[staged])['env']) == {
        'HOME',
        'PATH',
        'ANTHROPIC_API_KEY',
        'CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK',
    }
    assert sent and all('test-key' not in command for command in sent)
    everything = [*sent, *(content.decode() for content in uploads.values())]
    assert not [value for value in others.values() for text in everything if value in text]


_CODEX = {'provider': 'openai', 'argv': ('codex',), 'env': {'CODEX_API_KEY': 'test-key'}}


def _staged(monkeypatch: pytest.MonkeyPatch, made: CliRequest) -> dict:
    """What the supervisor is given for *made*, as staged in request.json."""
    box = FakeSandbox(False, [_USERS])
    uploads: dict[str, bytes] = {}
    monkeypatch.setattr(box, 'upload', lambda content, path: uploads.update({path: content}))
    packet = {'data': '', 'status': {'exit_code': 0, 'stop_reason': None}, 'started': True}
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: packet)
    SandboxBackend(box).run_cli(made, lambda event: None)
    (staged,) = [content for path, content in uploads.items() if path.endswith('request.json')]
    return json.loads(staged)


@pytest.mark.parametrize(
    'changes,package',
    [
        pytest.param({}, '@anthropic-ai/claude-code', id='claude'),
        pytest.param(_CODEX, '@openai/codex', id='codex'),
    ],
)
def test_the_supervisor_knows_what_installs_the_tested_release(
    monkeypatch: pytest.MonkeyPatch, changes: dict[str, object], package: str
) -> None:
    # A sandbox with another release is refused with this command (test_cli_versions.py).
    made = request(**changes)
    install = (
        f'npm install -g --prefix /usr/local {package}@{SUPPORTED_CLIS[made.provider].version}'
    )
    assert _staged(monkeypatch, made)['install_command'] == install


@pytest.mark.parametrize(
    'changes,switch',
    [pytest.param({}, '1', id='claude'), pytest.param(_CODEX, None, id='codex')],
)
def test_claude_code_is_told_to_ask_no_other_model_after_a_refusal(
    monkeypatch, changes: dict[str, object], switch: str | None
) -> None:
    # For some refusals Claude Code asks another model and goes on: a run of one model
    # must end there. tests/agents/test_cli_refusal.py replays what the CLI prints.
    env = _staged(monkeypatch, request(**changes))['env']
    assert env.get('CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK') == switch


@pytest.mark.parametrize(
    'changes,log',
    [
        pytest.param({}, None, id='claude'),
        pytest.param(
            _CODEX,
            'error,codex_mcp_startup=warn,opentelemetry_sdk=off,opentelemetry_otlp=off,'
            'codex_core::session=info',
            id='codex',
        ),
    ],
)
def test_codex_logs_the_model_that_answered(
    monkeypatch: pytest.MonkeyPatch, changes: dict[str, object], log: str | None
) -> None:
    # Codex's own default filter first, which RUST_LOG replaces (see deepgym.cli_codex_log).
    assert _staged(monkeypatch, request(**changes))['env'].get('RUST_LOG') == log


def test_a_request_changed_after_its_checks_is_refused_before_staging() -> None:
    box = FakeSandbox(False, [_USERS])
    backend = SandboxBackend(box)
    uploaded = list(box.uploads)
    added = request()
    added.env['DAYTONA_API_KEY'] = 'infrastructure'  # frozen=True does not freeze the dict
    copied = request().model_copy(update={'env': {'LD_PRELOAD': '/tmp/evil.so'}})  # no checks
    for changed in (added, copied):
        with pytest.raises(ValueError, match='only a non-empty ANTHROPIC_API_KEY'):
            backend.run_cli(changed, lambda event: None)
    assert box.uploads == uploaded
    assert not any('/opt/deepgym-staging/cli-' in command for command in box.commands)


def test_a_supervisor_error_never_carries_the_key(monkeypatch) -> None:
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    status = {'exit_code': -1, 'stop_reason': None, 'error': 'could not start with test-key'}
    packet = {'data': '', 'status': status, 'started': True}
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: packet)
    with pytest.raises(SandboxError, match=r'could not start with \[REDACTED\]') as failure:
        backend.run_cli(request(), lambda event: None)
    assert 'test-key' not in str(failure.value)


def test_callback_budget_stop_reaches_root_supervisor(monkeypatch) -> None:
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    packets = iter(
        [
            {
                'data': base64.b64encode(b'{"type":"assistant"}\n').decode(),
                'status': None,
                'alive': True,
                'started': True,
            },
            {
                'data': '',
                'status': {'exit_code': -9, 'stop_reason': 'turn_budget'},
                'started': True,
            },
        ]
    )
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: next(packets))
    monkeypatch.setattr(cli_runtime.time, 'sleep', lambda seconds: None)
    result = backend.run_cli(request(), lambda event: 'turn_budget')
    assert result.stop_reason == 'turn_budget'
    assert any('/stop' in command for command in backend._sandbox.commands)


@pytest.mark.parametrize(
    'stop,effort,read',
    [
        ('time_budget', 'xhigh', ('time_budget', 'xhigh')),
        ('output_limit', None, ('output_limit', None)),  # the supervisor's own stops
        (None, 'high sk-ant', (None, None)),  # other stops: test_cli_failed_hidden.MALFORMED
        (None, {'effort': 'high'}, (None, None)),
    ],
    ids=['known', 'output limit', 'any other text', 'not text'],
)
def test_the_supervisor_status_gives_only_a_known_stop_reason_and_effort(
    monkeypatch, stop, effort, read
) -> None:
    status = {'exit_code': 0, 'stop_reason': stop, 'reasoning_effort': effort}
    ended = {'data': '', 'status': status, 'started': True}
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: ended)
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))

    result = backend.run_cli(request(), lambda event: None)

    assert (result.stop_reason, result.reasoning_effort) == read


class _Shell:
    """Run the runtime's own trusted command in this machine's shell, as the sandbox would."""

    def exec_trusted(self, command: str, timeout: int) -> ExecResult:
        done = subprocess.run(
            ['sh', '-c', command], capture_output=True, text=True, timeout=timeout
        )
        return ExecResult(done.returncode, done.stdout + done.stderr)


def _eventually(check: Callable[[], bool]) -> bool:
    for _ in range(100):
        if check():
            return True
        time.sleep(0.1)
    return False


def _pid_written(directory: Path) -> int:
    """Return the pid a stand-in worker wrote to *directory*, once the file has its text."""
    written = directory / 'pid'
    # The file exists a moment before its text does.
    assert _eventually(lambda: written.exists() and written.read_text() != '')
    return int(written.read_text())


# What the worker does when the host launches it, with a sleep in place of the supervision.
_HELD = """
import os, sys, time
from pathlib import Path
from deepgym import _cli_worker

directory = Path(sys.argv[1])
_cli_worker._detach(directory)
(directory / 'pid').write_text(str(os.getpid()))
time.sleep(60)
"""


def test_a_poll_sees_the_supervisor_alive_until_its_process_ends(tmp_path: Path) -> None:
    launch = subprocess.run(
        [sys.executable, '-c', _HELD, str(tmp_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=60,
    )
    # The launcher is back while the supervisor runs on, and the lock was taken first.
    assert launch.returncode == 0
    assert cli_runtime._poll(_Shell(), str(tmp_path), 0)['alive'] is True
    os.kill(_pid_written(tmp_path), signal.SIGKILL)
    assert _eventually(lambda: not cli_runtime._poll(_Shell(), str(tmp_path), 0)['alive'])


def test_a_supervisor_that_crashes_leaves_its_lock_free_and_no_status(tmp_path: Path) -> None:
    # No request.json: the real supervisor dies at its first line.
    launch = subprocess.run(
        [sys.executable, '-I', _cli_worker.__file__, 'supervise', str(tmp_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=60,
    )
    assert launch.returncode == 0
    gone = {'data': '', 'status': None, 'alive': False, 'started': False}
    assert _eventually(lambda: cli_runtime._poll(_Shell(), str(tmp_path), 0) == gone)


def test_the_package_imports_on_a_host_without_fcntl() -> None:
    # The host reads the provider hosts from the worker's module, and only the sandbox,
    # where the worker runs, has to be Unix.
    blocked = "import sys; sys.modules['fcntl'] = None; import deepgym"
    run = subprocess.run(
        [sys.executable, '-c', blocked], capture_output=True, text=True, timeout=60
    )
    assert run.returncode == 0, run.stderr


def test_a_supervisor_that_reports_while_it_is_probed_is_not_read_as_dead(
    monkeypatch, capsys, tmp_path: Path
) -> None:
    (tmp_path / 'alive').touch()
    probe = fcntl.flock

    def report_then_probe(lock: object, operation: int) -> None:
        # The supervisor writes its status and ends just as the poll reaches its lock.
        (tmp_path / 'status.json').write_text('{"exit_code": 0}')
        probe(lock, operation)

    monkeypatch.setattr(fcntl, 'flock', report_then_probe)
    monkeypatch.setattr(sys, 'argv', ['poll', str(tmp_path), '0'])
    exec(cli_runtime._POLL, {})
    packet = json.loads(capsys.readouterr().out)
    assert packet['alive'] is False
    assert packet['status'] == {'exit_code': 0}


@pytest.mark.parametrize('supervisor', [False, True], ids=['launcher', 'supervisor'])
def test_the_lock_is_held_before_the_launcher_returns(
    monkeypatch, tmp_path: Path, supervisor: bool
) -> None:
    seen = []
    opened = []
    real_open = os.open

    def open_recorded(*args: object, **kwargs: object) -> int:
        opened.append(real_open(*args, **kwargs))
        return opened[-1]

    def fork() -> int:
        # The launcher returns right after the fork, so a poll may probe from here on.
        with (tmp_path / 'alive').open('rb') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                seen.append('free')
            except BlockingIOError:
                seen.append('held')
        return 0 if supervisor else 1

    def leave(code: int) -> None:
        raise SystemExit(code)

    monkeypatch.setattr(os, 'open', open_recorded)
    monkeypatch.setattr(os, 'fork', fork)
    monkeypatch.setattr(os, '_exit', leave)
    monkeypatch.setattr(os, 'setsid', lambda: seen.append('own session'))
    try:
        if supervisor:
            _cli_worker._detach(tmp_path)
        else:
            with pytest.raises(SystemExit) as left:
                _cli_worker._detach(tmp_path)
            assert left.value.code == 0
    finally:
        for descriptor in opened:
            os.close(descriptor)
    assert seen == (['held', 'own session'] if supervisor else ['held'])


# A stand-in worker that detaches as the real one does and holds on to its stderr.
_DETACHES = """
import os, sys, time
from pathlib import Path

if os.fork():
    os._exit(0)
(Path(sys.argv[2]) / 'pid').write_text(str(os.getpid()))
time.sleep(60)
"""


def test_the_launch_returns_while_the_supervisor_runs_on(tmp_path: Path) -> None:
    (tmp_path / 'worker.py').write_text(_DETACHES)
    began = time.monotonic()
    cli_runtime._start(_Shell(), f'{tmp_path}/worker.py', str(tmp_path), acted=False)
    waited = time.monotonic() - began
    os.kill(_pid_written(tmp_path), signal.SIGKILL)
    assert waited < 30


def test_a_supervisor_that_fails_to_start_says_why(tmp_path: Path) -> None:
    # It dies before it detaches, as the real worker does where python3 is too old for it.
    (tmp_path / 'worker.py').write_text("raise SystemExit('unsupported operand type')")
    with pytest.raises(SandboxUnreachableError, match='did not start: unsupported operand'):
        cli_runtime._start(_Shell(), f'{tmp_path}/worker.py', str(tmp_path), acted=False)
    # It never took the lock, and the cleanup's poll reads that as gone, not as an error.
    gone = {'data': '', 'status': None, 'alive': False, 'started': False}
    assert cli_runtime._poll(_Shell(), str(tmp_path), 0) == gone


def _session(backend: SandboxBackend) -> Session:
    session = Session(
        MultiTurnEnvironment(task='task', final_verifier_code='print(1)', cli_provider_egress=True),
        backend,
    )
    session.start()
    return session


@pytest.mark.parametrize(
    ('started', 'printed', 'verdict'),
    [(False, b'', False), (True, b'', True), (True, b'{"type":"system"}\n', True)],
    ids=['before-the-cli-started', 'cli-started-and-silent', 'while-the-cli-ran'],
)
def test_a_dead_supervisor_ends_a_run_that_has_no_deadline(
    monkeypatch, started: bool, printed: bytes, verdict: bool
) -> None:
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    polls = []

    def poll(*args: object) -> dict:
        polls.append(args)
        if len(polls) > 2:
            pytest.fail('kept polling a supervisor that is gone')
        data = base64.b64encode(printed if len(polls) == 1 else b'').decode()
        return {'data': data, 'status': None, 'alive': False, 'started': started}

    monkeypatch.setattr(cli_runtime, '_poll', poll)
    monkeypatch.setattr(cli_runtime.time, 'sleep', lambda seconds: None)
    monkeypatch.setattr(backend, 'verify', lambda *args, **kwargs: pytest.fail('graded a dead run'))
    session = _session(backend)
    with pytest.raises(SandboxError, match='CLI supervisor died') as raised:
        session.run_cli(request(timeout=None), lambda event: None)
    # Ours when no CLI had started. Once one has, the policy's doing can't be ruled out,
    # whatever the CLI had printed by the time the host looked.
    assert isinstance(raised.value, SandboxUnreachableError) is not verdict
    result = session.score()
    assert result.has_verdict is verdict
    assert result.score == 0 and not result.passed
    assert (result.error_type == 'policy_sandbox_failure') is verdict
    assert 'CLI supervisor died' in result.stderr + result.output
    assert session.trajectory.steps[0][1].events == (({'type': 'system'},) if printed else ())


@pytest.mark.parametrize(
    ('outage', 'verdict'), [(True, False), (False, True)], ids=['outage', 'died-with-the-cli']
)
def test_a_failed_cleanup_keeps_what_ended_the_run(
    monkeypatch, outage: bool, verdict: bool
) -> None:
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    original = backend.exec_trusted

    def execute(command: str, timeout: int) -> ExecResult:
        if 'rm -rf' in command:
            return ExecResult(1, 'busy')
        return original(command, timeout)

    def poll(*args: object) -> dict:
        if outage:
            raise ConnectionError('sandbox unreachable')
        return {'data': '', 'status': None, 'alive': False, 'started': True}

    monkeypatch.setattr(backend, 'exec_trusted', execute)
    monkeypatch.setattr(cli_runtime, '_poll', poll)
    session = _session(backend)
    with pytest.raises(cli_runtime.CliExecutionError, match='staging cleanup failed') as raised:
        session.run_cli(request(timeout=None), lambda event: None)
    # The cleanup's failure is reported, and what ended the run still decides the verdict.
    ended = ConnectionError if outage else SandboxError
    assert type(raised.value.__cause__) is ended
    assert session.score().has_verdict is verdict


@pytest.mark.parametrize(
    ('gone', 'waited', 'verdict'),
    [(False, 0, True), (True, 0, True), (True, 7200, False)],
    ids=['cleanup-answers', 'sandbox-gone', 'host-took-longer'],
)
def test_a_cli_run_still_going_at_the_end_of_its_sandbox_lifetime(
    monkeypatch, gone: bool, waited: int, verdict: bool
) -> None:
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    session = _session(backend)
    clock, passed = time.monotonic, [float(waited)]  # the host took *waited* seconds first
    monkeypatch.setattr(time, 'monotonic', lambda: clock() + passed[0])
    expired = SandboxExpiredError('the sandbox reached the end of its lifetime')
    answered = backend.exec_trusted

    def execute(command: str, timeout: int) -> ExecResult:
        if gone and passed[0] > waited:  # a retired sandbox answers nothing, cleanup included
            raise expired
        return answered(command, timeout)

    def poll(*args: object) -> dict:
        if gone or passed[0] == waited:
            passed[0] = waited + 3600.0  # the CLI works until the provider retires the sandbox
            raise expired
        return {'data': '', 'status': None, 'alive': False, 'started': True}

    monkeypatch.setattr(backend, 'exec_trusted', execute)
    monkeypatch.setattr(cli_runtime, '_poll', poll)
    with pytest.raises(SandboxExpiredError):
        session.run_cli(request(timeout=None), lambda event: None)
    session.finalize_cli()  # as a CLI agent does once its run is over
    result = session.score()
    # The CLI's own time ran the lifetime out: graded, and marked as cut short. Where the
    # host took most of it, the provider ending the sandbox is not the policy's doing.
    assert (result.has_verdict, result.truncated) == (verdict, verdict)
    assert result.error_type == ('policy_sandbox_failure' if verdict else 'sandbox_error')
    assert result.score == 0


@pytest.mark.parametrize('cleanup_fails', [False, True], ids=['cleaned-up', 'cleanup-failed'])
def test_a_run_that_failed_frees_its_session_once_dropped(monkeypatch, cleanup_fails: bool) -> None:
    checked = cli_runtime._checked

    def check(backend: SandboxBackend, command: str) -> str:
        if cleanup_fails and command.startswith('rm -rf'):
            raise SandboxError('busy')
        return checked(backend, command)

    def run() -> weakref.ref[Session]:
        session = _session(SandboxBackend(FakeSandbox(False, [_USERS])))
        with pytest.raises(SandboxError):
            session.run_cli(request(timeout=None), lambda event: None)
        return weakref.ref(session)

    died = {'data': '', 'status': None, 'alive': False, 'started': True}
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: died)
    monkeypatch.setattr(cli_runtime, '_checked', check)
    # An error holds every frame it passed through. Kept in a name on one of them, it would
    # hold itself, and with it the session, until a garbage collection: a Daytona session
    # that was dropped would go on reporting activity for its sandbox.
    gc.disable()
    try:
        assert run()() is None
    finally:
        gc.enable()


def test_the_host_waits_for_the_supervisor_launch(monkeypatch) -> None:
    box = FakeSandbox(False, [_USERS])
    packet = {'data': '', 'status': {'exit_code': 0, 'stop_reason': None}, 'started': True}
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: packet)
    SandboxBackend(box).run_cli(request(), lambda event: None)
    (launch,) = [command for command in box.commands if ' supervise ' in command]
    # A poll reads a free lock as a dead supervisor, so the lock is taken before this returns.
    assert not launch.rstrip().endswith('&')
    assert 'setsid' not in launch


def test_launch_then_rpc_failure_independently_destroys_containment(monkeypatch) -> None:
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    operations = []
    original = backend.exec_trusted

    def execute(command: str, timeout: int) -> ExecResult:
        if 'supervise' in command:
            operations.append('launch-took-effect')
            raise SandboxError('launch RPC response lost')
        if 'control.py stop' in command:
            operations.append('kernel-teardown')
        if '/stop' in command and 'write_text' in command:
            operations.append('stop-marker')
        if 'rm -rf' in command:
            operations.append('remove-credentials')
        return original(command, timeout)

    monkeypatch.setattr(backend, 'exec_trusted', execute)
    monkeypatch.setattr(
        cli_runtime,
        '_poll',
        lambda *args: {
            'data': '',
            'status': {'exit_code': -9, 'stop_reason': 'cancelled'},
            'started': True,
        },
    )
    with pytest.raises(SandboxError, match='launch RPC response lost'):
        backend.run_cli(request(), lambda event: None)
    assert operations == [
        'launch-took-effect',
        'kernel-teardown',
        'stop-marker',
        'remove-credentials',
    ]


@pytest.mark.parametrize('failed_file', ['worker.py', 'request.json'])
def test_upload_failure_still_removes_staged_credentials(monkeypatch, failed_file: str) -> None:
    box = FakeSandbox(False, [_USERS])
    backend = SandboxBackend(box)
    uploaded = []

    def upload(content: bytes, path: str) -> None:
        uploaded.append(path)
        if path.endswith(failed_file):
            raise SandboxError('upload took effect, response lost')

    monkeypatch.setattr(box, 'upload', upload)
    with pytest.raises(SandboxError, match='upload took effect'):
        backend.run_cli(request(), lambda event: None)
    assert uploaded
    assert any('rm -rf -- /opt/deepgym-staging/cli-' in command for command in box.commands)
    assert not any('supervise' in command for command in box.commands)


def test_containment_cleanup_failure_refuses_grading(monkeypatch) -> None:
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    monkeypatch.setattr(
        cli_runtime,
        '_poll',
        lambda *args: {
            'data': '',
            'status': {'exit_code': 0, 'stop_reason': None},
            'started': True,
        },
    )

    def stop() -> None:
        raise SandboxError('namespace survived')

    monkeypatch.setattr(backend, 'stop_agent', stop)
    monkeypatch.setattr(backend, 'verify', lambda *args, **kwargs: pytest.fail('unsafe grading'))
    session = Session(
        MultiTurnEnvironment(task='task', final_verifier_code='print(1)', cli_provider_egress=True),
        backend,
    )
    session.start()
    with pytest.raises(SandboxError, match='containment cleanup failed'):
        session.run_cli(request(), lambda event: None)
    assert session.failed_result is not None
    assert session.score() == session.failed_result
    assert session.score().score == 0 and not session.score().passed
    assert any('rm -rf' in command for command in backend._sandbox.commands)


def test_setup_and_desktop_share_containment_but_root_services_do_not() -> None:
    box = FakeSandbox(False, [_USERS])
    backend = SandboxBackend(box)
    assert '--pid=/opt/deepgym-staging/agent-processes/pid' in backend._as_agent
    backend.exec('setup-command', 10)
    assert '--pid=/opt/deepgym-staging/agent-processes/pid' in box.commands[-1]
    backend.exec_root('trusted-service', 10, offline=True, env={})
    assert '--pid=' not in box.commands[-1]


def test_staging_timeout_stops_setup_descendants_before_step_grading(monkeypatch) -> None:
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    now = [0.0]
    operations = []
    monkeypatch.setattr(cli_runtime.time, 'monotonic', lambda: now[0])

    def upload(content: bytes, path: str) -> None:
        if path.endswith('worker.py'):
            now[0] = 2.0

    def grade(output: str) -> float:
        assert operations == ['kernel-teardown']
        operations.append('step-grade')
        return 0.0

    monkeypatch.setattr(backend._sandbox, 'upload', upload)
    monkeypatch.setattr(backend, 'stop_agent', lambda: operations.append('kernel-teardown'))
    session = Session(
        MultiTurnEnvironment(task='task', step_verifier_code='print(0)', cli_provider_egress=True),
        backend,
    )
    monkeypatch.setattr(session, '_step_reward', grade)
    session.start()
    result = session.run_cli(request(timeout=1), lambda event: None)
    assert result.stop_reason == 'time_budget'
    assert operations == ['kernel-teardown', 'step-grade']
    assert not any('supervise' in command for command in backend._sandbox.commands)


def test_local_backend_refuses_root_service_before_running_anything() -> None:
    backend = LocalBackend()
    try:
        session = Session(MultiTurnEnvironment(task='task', root_service_start='true'), backend)
        with pytest.raises(SandboxError, match='isolated SandboxBackend'):
            session.start()
    finally:
        backend.close()


def test_root_service_runs_before_desktop_and_setup(monkeypatch) -> None:
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    calls = []
    monkeypatch.setattr(
        backend,
        'exec_root',
        lambda command, timeout, **kwargs: calls.append(('root', kwargs)) or ExecResult(0, 'ready'),
    )
    monkeypatch.setattr(backend, 'start_desktop', lambda: calls.append(('desktop', {})))
    monkeypatch.setattr(
        backend, 'exec', lambda *args: calls.append(('setup', {})) or ExecResult(0, '')
    )
    monkeypatch.setattr(backend, 'screenshot', lambda: 'png')
    session = Session(
        MultiTurnEnvironment(
            task='task',
            root_service_start='bash /opt/probe/start.sh',
            desktop=True,
            setup_script='browser',
        ),
        backend,
    )
    session.start()
    assert [name for name, _ in calls] == ['root', 'desktop', 'setup']
    assert calls[0][1]['offline'] is True
    assert set(calls[0][1]['env']) == {'PATH'}


def test_cli_is_one_action_and_never_replays_commands(monkeypatch) -> None:
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    event = {'type': 'tool', 'command': 'touch already-ran'}
    execution = CliExecution(events=(event,), output='DONE\n', exit_code=0)
    monkeypatch.setattr(backend, 'run_cli', lambda request, observer: execution)
    session = Session(MultiTurnEnvironment(task='task', cli_provider_egress=True), backend)
    session.start()
    count = len(backend._sandbox.commands)
    assert session.run_cli(request(), lambda event: None) == execution
    assert session.done
    assert len(session.trajectory.steps) == 1
    action = session.trajectory.steps[0][1]
    assert action.action_type == 'cli'
    assert action.events == (event,)
    assert len(backend._sandbox.commands) == count
    assert 'test-key' not in action.model_dump_json()


@pytest.mark.parametrize('allowed', [False, True], ids=['default', 'opted-in'])
@pytest.mark.parametrize(
    ('agent_type', 'provider', 'credential', 'switch'),
    [
        (ClaudeCodeAgent, 'anthropic', 'ANTHROPIC_API_KEY', ('--disallowedTools', 'WebSearch')),
        (CodexAgent, 'openai', 'CODEX_API_KEY', ('--web-search', 'disabled')),
    ],
    ids=['claude', 'codex'],
)
def test_a_cli_keeps_web_search_only_where_the_environment_allows_it(
    monkeypatch,
    agent_type: type,
    provider: str,
    credential: str,
    switch: tuple[str, str],
    allowed: bool,
) -> None:
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    launched = []

    def run(request: CliRequest, observer: object) -> CliExecution:
        launched.append(request.argv)
        return CliExecution(events=(), output='', exit_code=0)

    monkeypatch.setattr(backend, 'run_cli', run)
    environment = MultiTurnEnvironment(
        task='task', cli_provider_egress=True, cli_web_search=allowed
    )
    session = Session(environment, backend)
    session.start()
    argv = agent_type(model='fixture-model')._argv('find the fix', Budget())
    session.run_cli(
        request(argv=argv, provider=provider, env={credential: 'test-key'}), lambda event: None
    )
    (sent,) = launched
    # Last among the options: Claude Code's flag takes a list, which only `--` closes.
    assert sent == (argv if allowed else (*argv[:-2], *switch, '--', 'find the fix'))
    # The trace holds the command line that ran, and says it in so many words.
    assert session.trajectory.steps[0][1].content == shlex.join(sent)
    assert session.trajectory.final_observation.metadata['web_search'] is allowed


def test_the_web_search_switch_ends_a_command_line_without_a_separator() -> None:
    switched = cli_runtime.without_web_search(request())
    assert switched.argv == ('claude', '-p', 'task', '--disallowedTools', 'WebSearch')


def test_the_web_search_switch_takes_the_cli_by_its_path() -> None:
    argv = ('/usr/local/bin/claude', '-p', 'task')
    assert cli_runtime.without_web_search(request(argv=argv)).argv[-2:] == (
        '--disallowedTools',
        'WebSearch',
    )


@pytest.mark.parametrize(
    'argv',
    [
        ('bash', '-c', 'claude --print "$1"', '--', 'task'),
        ('sh', '-c', 'claude --print "$0"', 'task'),
    ],
    ids=['with-a-separator', 'without-one'],
)
def test_a_session_refuses_a_wrapped_cli_while_web_search_is_off(argv: tuple[str, ...]) -> None:
    # On a wrapper the switch would be the shell's own arguments: the CLI would take
    # `WebSearch` as its task, or start with web search on under a trace that says off.
    session = _session(SandboxBackend(FakeSandbox(False, [_USERS])))
    with pytest.raises(IncompatibleTaskError, match='does not start claude itself'):
        session.run_cli(request(argv=argv), lambda event: None)
    assert not session.trajectory.steps


def test_web_search_needs_cli_provider_egress() -> None:
    with pytest.raises(ValidationError, match='cli_web_search requires cli_provider_egress'):
        MultiTurnEnvironment(task='task', cli_web_search=True)


def test_cli_action_cannot_be_replayed_through_step() -> None:
    backend = LocalBackend()
    try:
        session = Session(MultiTurnEnvironment(task='task', allowed_actions={'cli'}), backend)
        session.start()
        with pytest.raises(ActionError, match='Session.run_cli'):
            session.step(Action(action_type='cli', content='touch unsafe'))
    finally:
        backend.close()


def test_events_and_output_redact_known_key_before_observer(monkeypatch) -> None:
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    raw = b'{"type":"assistant","nested":[{"text":"test-key"}],"tokens":12}\nkey=test-key\n'
    packet = {
        'data': base64.b64encode(raw).decode(),
        'status': {'exit_code': 0, 'stop_reason': None},
        'started': True,
    }
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: packet)
    observed = []
    result = backend.run_cli(request(), lambda event: observed.append(event))
    assert 'test-key' not in result.model_dump_json()
    assert observed[0]['nested'] == [{'text': '[REDACTED]'}]
    assert observed[0]['tokens'] == 12


def test_value_found_in_one_event_is_redacted_in_observed_events(monkeypatch) -> None:
    """A .env value read in one event and echoed bare in another; the values are fake."""
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    lines = [
        {'type': 'user', 'content': '     1→DB_PASSWORD=fake-horse-battery-9\n'},
        {'type': 'assistant', 'text': 'It is fake-horse-battery-9'},
    ]
    raw = ''.join(json.dumps(line) + '\n' for line in lines).encode()
    packet = {
        'data': base64.b64encode(raw).decode(),
        'status': {'exit_code': 0, 'stop_reason': None},
        'started': True,
    }
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: packet)
    observed = []
    result = backend.run_cli(request(), lambda event: observed.append(event))
    assert 'fake-horse-battery-9' not in result.model_dump_json()
    assert observed[1] == {'type': 'assistant', 'text': 'It is [REDACTED]'}


def test_cli_argv_cannot_carry_the_key_in_any_form() -> None:
    encoded = base64.b64encode(b'fake-provider-key-0123').decode()
    with pytest.raises(ValidationError, match='argv cannot contain ANTHROPIC_API_KEY'):
        request(
            argv=('claude', '-p', f'auth {encoded}'),
            env={'ANTHROPIC_API_KEY': 'fake-provider-key-0123'},
        )


def test_cli_failure_keeps_already_observed_events(monkeypatch) -> None:
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    event = {'type': 'assistant', 'text': 'partial'}

    def fail(request, observer):
        observer(event)
        raise SandboxError('transport lost')

    monkeypatch.setattr(backend, 'run_cli', fail)
    session = Session(MultiTurnEnvironment(task='task', cli_provider_egress=True), backend)
    session.start()
    with pytest.raises(SandboxError, match='transport lost'):
        session.run_cli(request(), lambda event: None)
    assert session.trajectory.steps[0][1].events == (event,)
    assert session.done


def test_step_budget_restricts_command_timeout(monkeypatch) -> None:
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    timeouts = []
    monkeypatch.setattr(
        backend, 'exec', lambda command, timeout: timeouts.append(timeout) or ExecResult(0, '')
    )
    session = Session(MultiTurnEnvironment(task='task', timeout_per_step=30), backend)
    session.start()
    session.step(Action(action_type='bash', content='true'), timeout=0.25)
    session.step(Action(action_type='bash', content='true'), timeout=100)
    assert 0 < timeouts[0] <= 0.25
    assert timeouts[1] == 30


@pytest.mark.parametrize('timeout', [0, -1, float('nan'), float('inf')])
def test_step_rejects_invalid_budget_timeout(timeout: float) -> None:
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    session = Session(MultiTurnEnvironment(task='task'), backend)
    session.start()
    with pytest.raises(ValueError, match='finite and positive'):
        session.step(Action(action_type='bash', content='true'), timeout=timeout)


def test_observer_accounts_for_trailing_events_after_budget_stop(monkeypatch) -> None:
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    raw = b'{"type":"tool"}\n{"type":"result","usage":{"tokens":123}}\n'
    packet = {
        'data': base64.b64encode(raw).decode(),
        'status': {'exit_code': 0, 'stop_reason': None},
        'started': True,
    }
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: packet)
    observed = []

    def observer(event: dict) -> str:
        observed.append(event)
        return 'turn_budget'

    result = backend.run_cli(request(), observer)
    assert observed[-1]['usage'] == {'tokens': 123}
    assert result.stop_reason == 'turn_budget'
    assert sum('/stop' in command for command in backend._sandbox.commands) == 1


def test_gui_action_and_screenshot_share_remaining_deadline(monkeypatch) -> None:
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    monkeypatch.setattr(backend, 'start_desktop', lambda: None)
    now = [100.0]
    timeouts = []

    def act(action: Action, *, timeout: float) -> None:
        timeouts.append(('action', timeout))
        now[0] += 0.6

    def screenshot(*, timeout: float | None = None) -> str:
        if timeout is not None:
            timeouts.append(('screenshot', timeout))
        return 'png'

    monkeypatch.setattr(backend, 'act', act)
    monkeypatch.setattr(backend, 'screenshot', screenshot)
    monkeypatch.setattr('deepgym.session.time.monotonic', lambda: now[0])
    session = Session(
        MultiTurnEnvironment(
            task='task',
            desktop=True,
            allowed_actions={'click'},
            timeout_per_step=120,
        ),
        backend,
    )
    session.start()
    session.step(Action(action_type='click', x=1, y=2), timeout=1.0)
    assert timeouts[0] == ('action', 1.0)
    assert timeouts[1][0] == 'screenshot'
    assert timeouts[1][1] == pytest.approx(0.4)


@pytest.mark.parametrize('bridge_ready', [False, True])
@pytest.mark.parametrize('stop_reason', ['time_budget', 'turn_budget'])
def test_worker_does_not_launch_cli_after_setup_exhausts_budget(
    monkeypatch, tmp_path, bridge_ready: bool, stop_reason: str
) -> None:
    config = {
        'provider': 'anthropic',
        'timeout': 1,
        'uid': 997,
        'namespace': ['nsenter'],
        'prefix': ['setpriv'],
        'argv': ['claude'],
        'env': {},
        'cwd': str(tmp_path),
    }
    (tmp_path / 'request.json').write_text(json.dumps(config))
    now = [0.0]
    calls = []

    def popen(argv, **kwargs):
        calls.append(argv)
        if bridge_ready:
            (tmp_path / 'port').write_text('12345')
        if stop_reason == 'time_budget':
            now[0] = 2.0
        else:
            (tmp_path / 'stop').write_text(stop_reason)
        return SimpleNamespace(pid=999, poll=lambda: None, wait=lambda **kwargs: -9)

    server = SimpleNamespace(
        serve_forever=lambda: None,
        shutdown=lambda: None,
        server_close=lambda: None,
        socket=SimpleNamespace(listen=lambda queue: None),
    )
    monkeypatch.setattr(_cli_worker.socketserver, 'ThreadingUnixStreamServer', lambda *args: server)
    monkeypatch.setattr(
        _cli_worker.threading, 'Thread', lambda **kwargs: SimpleNamespace(start=lambda: None)
    )
    monkeypatch.setattr(_cli_worker.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(_cli_worker.subprocess, 'Popen', popen)
    monkeypatch.setattr(_cli_worker.os, 'pidfd_open', lambda pid: 123, raising=False)
    monkeypatch.setattr(_cli_worker.signal, 'pidfd_send_signal', lambda *args: None, raising=False)
    monkeypatch.setattr(_cli_worker.os, 'close', lambda fd: None)
    monkeypatch.setattr(_cli_worker.os, 'killpg', lambda *args: None)
    _cli_worker._supervise(tmp_path)
    assert len(calls) == 1
    assert 'bridge' in calls[0]
    status = json.loads((tmp_path / 'status.json').read_text())
    assert status['stop_reason'] == stop_reason
    assert status['exit_code'] == -1


@pytest.mark.parametrize('provider', ['anthropic', 'openai'])
@pytest.mark.parametrize(('vm_context', 'online'), [(False, False), (True, False), (True, True)])
def test_worker_passes_loopback_only_bypass_to_cli_and_child_environment(
    monkeypatch, tmp_path, provider: str, vm_context: bool, online: bool
) -> None:
    config = {
        'provider': provider,
        'timeout': 10,
        'namespace': [] if online else ['nsenter'],
        'prefix': ['setpriv'],
        'argv': ['fixture-cli'],
        'vm_context': vm_context,
        'env': {'NO_PROXY': '*', 'no_proxy': '*'},
        'cwd': str(tmp_path),
    }
    (tmp_path / 'request.json').write_text(json.dumps(config))
    captured = {}
    request_left = []

    def popen(argv, **kwargs):
        # The staged request, which holds the key, is emptied before anything starts.
        request_left.append((tmp_path / 'request.json').read_bytes())
        if 'bridge' in argv:
            (tmp_path / 'port').write_text('12345')
        else:
            captured.update(kwargs['env'])
        return SimpleNamespace(pid=999, poll=lambda: 0, wait=lambda **kwargs: 0)

    server = SimpleNamespace(
        serve_forever=lambda: None,
        shutdown=lambda: None,
        server_close=lambda: None,
        socket=SimpleNamespace(listen=lambda queue: None),
    )
    monkeypatch.setattr(_cli_worker.socketserver, 'ThreadingUnixStreamServer', lambda *args: server)
    monkeypatch.setattr(
        _cli_worker.threading, 'Thread', lambda **kwargs: SimpleNamespace(start=lambda: None)
    )
    monkeypatch.setattr(_cli_worker.subprocess, 'Popen', popen)
    monkeypatch.setattr(_cli_worker.os, 'pidfd_open', lambda pid: 123, raising=False)
    monkeypatch.setattr(_cli_worker.signal, 'pidfd_send_signal', lambda *args: None, raising=False)
    monkeypatch.setattr(_cli_worker.os, 'close', lambda fd: None)
    lifecycle: list[str] = []
    monkeypatch.setattr(_cli_worker, '_adopt_descendants', lambda: lifecycle.append('adopt'))
    monkeypatch.setattr(_cli_worker, '_stop_descendants', lambda: lifecycle.append('reap'))
    _cli_worker._supervise(tmp_path)

    assert lifecycle == (['adopt', 'reap'] if vm_context else [])
    status = json.loads((tmp_path / 'status.json').read_text())
    assert status.get('tree_stopped', False) is vm_context
    assert request_left == [b'', b'']
    assert captured['NO_PROXY'] == captured['no_proxy']
    bypass = {'no': captured['no_proxy']}
    for host in (
        'localhost:8000',
        'localhost.:8000',
        '127.0.0.1:8000',
        '::1',
        '[::1]:8000',
        '0:0:0:0:0:0:0:1',
        '[0:0:0:0:0:0:0:1]:8000',
    ):
        assert proxy_bypass_environment(host, bypass), host
    for host in (
        'api.anthropic.com:443',
        'api.openai.com:443',
        'example.com:80',
        'localhost.example.com:8000',
        '10.0.0.1:8000',
        '169.254.169.254:80',
        '[2001:4860:4860::8888]:443',
        '127.0.0.2:8000',
        '[::ffff:127.0.0.1]:8000',
    ):
        assert not proxy_bypass_environment(host, bypass), host
    for variable in ('HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy'):
        if online:
            assert variable not in captured
        else:
            assert captured[variable] == 'http://127.0.0.1:12345'


@pytest.mark.parametrize('acted', [False, True])
def test_a_verifier_upload_the_agent_may_have_blocked(monkeypatch, acted: bool) -> None:
    """The verifier's folder is on the disk the agent shares: once it acted, a failed upload
    (the disk it filled) is its judged 0, like any write; before, no verdict."""
    box = FakeSandbox(False, [_USERS])
    backend = SandboxBackend(box)

    def disk_full(content: bytes, path: str) -> None:
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    session = Session(MultiTurnEnvironment(task='task', final_verifier_code='print(1)'), backend)
    session.start()
    if acted:
        session.step(Action(action_type='bash', content='true'))
    monkeypatch.setattr(box, 'upload', disk_full)

    if not acted:
        with pytest.raises(VerifierError, match='Could not upload the verifier'):
            session.score()
        return
    result = session.score()
    assert (result.has_verdict, result.error_type) == (True, 'policy_sandbox_failure')


@pytest.mark.parametrize('acted', [False, True])
def test_a_verifier_timeout_with_no_output_blames_only_an_agent_that_acted(
    monkeypatch, acted: bool
) -> None:
    """Before any action the work directory holds only the environment's files: a verifier
    timeout whose output was lost is ours then, not a policy zero."""
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    session = Session(MultiTurnEnvironment(task='task', final_verifier_code='print(1)'), backend)
    session.start()
    if acted:
        session.step(Action(action_type='bash', content='true'))

    def lost(*args, **kwargs):
        raise SandboxTimeoutError('verifier exceeded 30s', '')

    monkeypatch.setattr(backend, 'verify', lost)
    if not acted:
        with pytest.raises(VerifierError, match='before the agent acted'):
            session.score()
        return
    result = session.score()
    assert (result.has_verdict, result.error_type) == (True, 'policy_sandbox_failure')
