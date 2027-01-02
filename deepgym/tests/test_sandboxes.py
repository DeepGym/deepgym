"""Sandbox providers and the code that runs on them, against fakes (no provider needed).

Live runs on real providers are in test_sandboxes_live.py.
"""

import asyncio
import base64
import contextlib
import gc
import importlib
import itertools
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import types
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath

import httpx
import pytest

from deepgym import AsyncDeepGym, ComputerUseEnvironment, DeepGym
from deepgym.exceptions import (
    DeepGymError,
    SandboxError,
    SandboxExpiredError,
    SandboxUnreachableError,
    VerifierError,
    is_infrastructure_failure,
)
from deepgym.file_listing import LISTING_SCRIPT, FileStat
from deepgym.judge import RUNTIME_FILE, SANDBOX_ROOT, JudgeJob, sandbox_judge, sandbox_uploads
from deepgym.models import Action, Environment, MultiTurnEnvironment
from deepgym.sandbox import (
    build_run_result,
    error_result,
    run_judge_in_sandbox,
    split_wrapped_output,
)
from deepgym.sandboxes import (
    TRUSTED_PATH,
    ExecResult,
    SandboxDiedError,
    SandboxImage,
    SandboxTimeoutError,
    open_sandbox,
    protocol,
    sealed_path,
)
from deepgym.sandboxes.apple import AppleContainer
from deepgym.sandboxes.cli import DEFAULT_IMAGE
from deepgym.sandboxes.daytona import cleanup_sandbox, snapshot_digest, sweep_labelled
from deepgym.sandboxes.docker import DockerContainer
from deepgym.session import _SEALED_PATH_CHECK, SandboxBackend, Session, VerifierUploadError
from deepgym.verifier_template import guard_crashes, prepare_verifier
from tests.docker_cli import exec_answering

# Fake sandboxes pass session setup's check that only root can change TRUSTED_PATH.
_SEALED_NEEDLE = 'root would run what others can change'
_SEALED = (_SEALED_NEEDLE, sealed_path.SEALED)
_CONTAINED_AGENT_PREFIX = (
    '/usr/bin/nsenter --net=/opt/deepgym-netns -- '
    '/usr/bin/nsenter --pid=/opt/deepgym-staging/agent-processes/pid '
    '--mount=/opt/deepgym-staging/agent-processes/mnt -- /usr/bin/setpriv'
)


class FakeSandbox:
    """Records commands; answers from a script of (substring, result) pairs."""

    cleared: Mapping[str, str] = {}

    def __init__(self, network_blocked: bool, answers: list[tuple[str, str]]) -> None:
        self.id = 'fake'
        self.network_blocked = network_blocked
        self.lifetime_s = None
        self.answers = [_SEALED, *answers]
        self.commands: list[str] = []
        self.uploads: list[str] = []
        self.deleted = False
        self.delete_result: bool | None = None

    def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: int | None = None,
    ) -> ExecResult:
        # A session's command starts clean, with what it needs in the command itself. The judge of
        # one answer, alone in a new sandbox, gets its variables here.
        given = {name for name, value in (env or {}).items() if value}
        assert not given or 'DEEPGYM_ISOLATION' in given, sorted(given)
        self.commands.append(command)
        for needle, output in self.answers:
            if needle in command:
                return ExecResult(0, output)
        return ExecResult(0, '')

    def upload(self, content: bytes, path: str) -> None:
        self.uploads.append(path)

    def delete(self) -> bool | None:
        self.deleted = True
        return self.delete_result


class FakeDaytona:
    """Stands in for the Daytona client. Its sandboxes run commands as a sudoer, like
    Daytona's default snapshot, and answer from a script of (substring, result) pairs."""

    def __init__(self, answers: list[tuple[str, str]]) -> None:
        self.answers = [_SEALED, *answers]
        self.boxes: list[types.SimpleNamespace] = []

    def create(self, params: object, timeout: float = 60) -> types.SimpleNamespace:
        events: list[str] = []
        uploads: dict[str, bytes] = {}

        def exec_(command: str, **kwargs: object) -> types.SimpleNamespace:
            events.append(command)
            output = next((out for needle, out in self.answers if needle in command), '')
            return types.SimpleNamespace(exit_code=0, result=output)

        mouse = types.SimpleNamespace(click=lambda *a, **k: events.append('click'))
        box = types.SimpleNamespace(
            id='fake-daytona',
            params=params,
            events=events,
            uploads=uploads,
            process=types.SimpleNamespace(exec=exec_),
            fs=types.SimpleNamespace(
                upload_file=lambda data, path: uploads.update({path: data}),
                create_folder=lambda path, mode: None,
            ),
            computer_use=types.SimpleNamespace(
                start=lambda **kwargs: events.append('computer_use.start'),
                mouse=mouse,
                screenshot=types.SimpleNamespace(
                    take_compressed=lambda *a, **k: types.SimpleNamespace(screenshot='png')
                ),
            ),
        )
        self.boxes.append(box)
        return box

    def delete(self, sandbox: object, timeout: float = 60, wait: bool = False) -> None:
        sandbox.events.append('deleted')


# ---------------------------------------------------------------------------
# Container CLIs
# ---------------------------------------------------------------------------


@pytest.fixture()
def cli_calls(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    calls: list[list[str]] = []

    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, b'out', b'')

    monkeypatch.setattr(subprocess, 'run', fake_run)
    return calls


def test_docker_runs_offline_and_removes_with_rm(cli_calls: list[list[str]]) -> None:
    box = DockerContainer(image='img')
    box.exec('echo hi', cwd='/w', env={'A': '1'}, timeout=5)
    box.upload(b'x', '/p/f')
    box.delete()
    _look, run, exec_, upload, delete = cli_calls
    assert run[:2] == ['docker', 'run'] and {'--network', '--pids-limit', '--memory'} <= set(run)
    assert exec_ == [
        'docker', 'exec', '--workdir', '/w', '--env', 'A=1', box.id,
        '/usr/bin/timeout', '--kill-after=2', '5', '/bin/sh', '-c', 'echo hi',
    ]  # fmt: skip
    assert upload[:3] == ['docker', 'exec', '--interactive']
    assert delete == ['docker', 'rm', '--force', '--volumes', box.id]
    assert box.network_blocked


def test_apple_adds_netns_caps_and_deletes(cli_calls: list[list[str]]) -> None:
    box = AppleContainer(image='img')
    box.delete()
    assert '--cap-add' in cli_calls[0] and 'CAP_SYS_ADMIN' in cli_calls[0]
    assert cli_calls[1] == ['container', 'delete', '--force', box.id]
    assert not box.network_blocked


def test_cli_boots_the_given_image_or_the_default(cli_calls: list[list[str]]) -> None:
    open_sandbox('docker', 'python:3.11-slim')
    open_sandbox('apple')
    docker, apple = (call for call in cli_calls if call[1] == 'run')
    assert docker[-3:] == ['python:3.11-slim', 'sleep', 'infinity']
    assert apple[-3:] == [DEFAULT_IMAGE, 'sleep', 'infinity']


def test_cli_rejects_option_shaped_images_before_launch(cli_calls: list[list[str]]) -> None:
    with pytest.raises(SandboxError, match='image names'):
        DockerContainer(image='-invalid-image')
    assert cli_calls == []


def test_cli_timeout_exit_becomes_timeout_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(argv, 124 if argv[1] == 'exec' else 0, b'', b'')

    monkeypatch.setattr(subprocess, 'run', fake_run)
    box = DockerContainer(image='img')
    clock = itertools.chain([0.0], itertools.repeat(10.0))
    monkeypatch.setattr('deepgym.sandboxes.cli.time.monotonic', lambda: next(clock))
    with pytest.raises(SandboxTimeoutError):
        box.exec('sleep 99', timeout=5)


@pytest.mark.parametrize('daemon_answers', [True, False])
def test_a_cli_that_gives_no_answer_is_ours_only_if_the_daemon_cannot_answer(
    monkeypatch: pytest.MonkeyPatch, daemon_answers: bool
) -> None:
    """A daemon that still lists the running container was held by what ran in it (a child
    left with the output open, processes or memory used up): the command's own timeout.
    One that can't list containers failed itself: infrastructure, no verdict."""

    def hang(argv: list[str], stdin: bytes | None) -> subprocess.CompletedProcess:
        raise subprocess.TimeoutExpired(argv, 20, output=b'partial')

    listing = None if daemon_answers else SandboxError('docker could not list containers')
    box = exec_answering(monkeypatch, hang, listing)

    with pytest.raises(
        SandboxTimeoutError if daemon_answers else SandboxUnreachableError
    ) as caught:
        box.exec('work', timeout=5)
    assert is_infrastructure_failure(caught.value) is not daemon_answers


@pytest.mark.parametrize('daemon_answers', [True, False])
def test_a_failed_exec_is_the_commands_unless_the_daemon_cannot_answer(
    monkeypatch: pytest.MonkeyPatch, daemon_answers: bool
) -> None:
    """Even an exec that couldn't start (the container's process limit, used up by what ran
    before) stays the command's outcome while the daemon answers."""

    def fails(argv: list[str], stdin: bytes | None) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(argv, 126, b'', b'cannot start: resource limit')

    listing = None if daemon_answers else SandboxError('Cannot connect to the Docker daemon')
    box = exec_answering(monkeypatch, fails, listing)

    if daemon_answers:
        assert box.exec('work', timeout=5) == ExecResult(126, 'cannot start: resource limit')
        return
    with pytest.raises(SandboxUnreachableError):
        box.exec('work', timeout=5)


def test_cli_start_timeout_removes_the_container(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        calls.append(argv)
        if argv[1] == 'run':
            raise subprocess.TimeoutExpired(argv, 1)
        return subprocess.CompletedProcess(argv, 0, b'', b'')

    monkeypatch.setattr(subprocess, 'run', fake_run)
    with pytest.raises(SandboxError, match='did not start'):
        DockerContainer(image='img')
    assert ['docker', 'rm', '--force'] in [call[:3] for call in calls]


def test_cli_delete_fails_only_while_the_container_still_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    listing = ''

    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        if argv[1] == 'rm':
            return subprocess.CompletedProcess(argv, 1, b'', b'daemon busy')
        if argv[1] == 'ps':
            return subprocess.CompletedProcess(argv, 0, listing.encode(), b'')
        return subprocess.CompletedProcess(argv, 0, b'', b'')

    monkeypatch.setattr(subprocess, 'run', fake_run)
    box = DockerContainer(image='img')

    listing = json.dumps({'Names': box.id, 'Image': 'img', 'State': 'running', 'CreatedAt': ''})
    assert box.delete() is False
    listing = ''  # gone already (--rm, or killed from the console): nothing left to delete
    assert box.delete() is True


def _answering(monkeypatch: pytest.MonkeyPatch, answers: dict[str, tuple[int, str]]) -> None:
    """Fake the CLI: each command whose argv contains a key gets that (exit code, stdout)."""

    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        code, out = next((v for k, v in answers.items() if k in ' '.join(argv)), (0, ''))
        return subprocess.CompletedProcess(argv, code, out.encode(), b'inspect failed')

    monkeypatch.setattr(subprocess, 'run', fake_run)


_DIGEST = 'sha256:' + 'a6' * 32


def test_apple_reports_the_digest_its_container_booted(monkeypatch: pytest.MonkeyPatch) -> None:
    image = {'reference': 'docker.io/library/python:3.12-slim', 'descriptor': {'digest': _DIGEST}}
    _answering(monkeypatch, {'inspect': (0, json.dumps([{'configuration': {'image': image}}]))})

    booted = AppleContainer(image='python:3.12-slim').booted_image()

    assert booted == SandboxImage('docker.io/library/python:3.12-slim', _DIGEST, None)


def test_docker_reports_the_registry_digest_of_its_containers_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_id = 'sha256:' + 'cc' * 32
    _answering(monkeypatch, {
        '{{.Image}}': (0, f'{image_id}\n'),
        f'RepoDigests}}}} {image_id}': (0, json.dumps([f'python@{_DIGEST}'])),
    })  # fmt: skip
    pulled = DockerContainer(image='python:3.12-slim').booted_image()
    _answering(monkeypatch, {'{{.Image}}': (0, f'{image_id}\n'), 'RepoDigests': (0, '[]')})
    built = DockerContainer(image='deepgym-build:abc').booted_image()

    assert pulled == SandboxImage('python:3.12-slim', _DIGEST, None)
    assert (built.name, built.digest) == ('deepgym-build:abc', None)
    assert image_id in built.unavailable


def test_cli_image_lookup_failure_is_recorded_not_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    _answering(monkeypatch, {'inspect': (1, '')})

    booted = AppleContainer().booted_image()

    assert (booted.name, booted.digest) == (DEFAULT_IMAGE, None)
    assert 'inspect failed' in booted.unavailable


def test_daytona_snapshot_ref_carries_the_image_digest() -> None:
    hexdigest = 'ed' * 32

    assert snapshot_digest(f'cr.app.daytona.io/sbox/daytona-{hexdigest}:daytona') == (
        f'sha256:{hexdigest}'
    )
    assert snapshot_digest('cr.app.daytona.io/sbox/daytona-abc:daytona') is None
    assert snapshot_digest(None) is None


def test_unknown_provider_is_rejected() -> None:
    with pytest.raises(DeepGymError, match='Unknown sandbox provider'):
        open_sandbox('nope')  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Modal and E2B, against stand-ins for their SDKs
# ---------------------------------------------------------------------------


def _install(monkeypatch: pytest.MonkeyPatch, name: str, attrs: dict) -> None:
    module = types.ModuleType(name)
    for attr, value in attrs.items():
        setattr(module, attr, value)
    monkeypatch.setitem(sys.modules, name, module)


def e2b_sandbox_module(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Import the E2B sandbox module afresh, on the stand-in SDK installed as ``e2b``, which
    answers at once: E2B gives no news of a command whose stream it lost, with no wait. Its
    errors are E2B's own where DeepGym's failure rules look for them, in ``e2b.exceptions``.
    E2B itself does not work then, so no silence proves to be the sandbox's own doing (see
    test_e2b_unresponsive.py for what does)."""
    monkeypatch.setitem(sys.modules, 'e2b.exceptions', sys.modules['e2b'])
    before = ('sandbox', 'leftovers', 'seal', 'exec_record', 'processes', 'contact', 'exec_output')
    for name in before:
        monkeypatch.delitem(sys.modules, f'deepgym.sandboxes.e2b.{name}', raising=False)
    # A package keeps each module it imported as an attribute, which an import would take.
    monkeypatch.delattr('deepgym.sandboxes.e2b.leftovers', raising=False)
    module = importlib.import_module('deepgym.sandboxes.e2b.sandbox')
    # What a test asked for is not looked for when Python ends.
    monkeypatch.setattr(module.leftovers, '_asked', {})
    monkeypatch.setattr(module, 'UNREACHABLE_S', 0)
    for name in ('UNREACHABLE_S', 'POLL_S', '_BACKOFF_S'):
        monkeypatch.setattr(sys.modules['deepgym.sandboxes.e2b.contact'], name, 0)
    monkeypatch.setattr(sys.modules['deepgym.sandboxes.e2b.exec_record'], 'POLL_S', 0)
    monkeypatch.setattr(module, '_works', lambda: False)
    return module


def e2b_missing(base: type[Exception] = Exception) -> dict[str, type]:
    """The stand-in SDK's query for sandboxes, and its errors for what E2B does not have, a
    process, a file or a sandbox, named as the SDK names them. *base* is its SandboxException,
    which they are too."""
    missing = type('NotFoundError', (base,), {})
    return {
        'SandboxQuery': types.SimpleNamespace,
        'NotFoundException': missing,
        'FileNotFoundException': type('MissingError', (missing,), {}),
        'SandboxNotFoundException': type('GoneError', (missing,), {}),
    }


def e2b_commands(run: Callable[..., object]) -> types.SimpleNamespace:
    """E2B's commands, for a stand-in whose *run* answers each command as it ends: exec
    starts it in the background, *run* answers once exec waits for its end, and E2B holds
    no exit code for exec to ask for after a stream it lost. The one command in the foreground
    names E2B's daemon."""

    def start(script: str, **options: object) -> object:
        if not options.pop('background', False):
            return types.SimpleNamespace(stdout='daemon 326\n')
        return types.SimpleNamespace(pid=1, wait=lambda **heard: run(script, **options))

    def forgotten(pid: int, **options: object) -> object:
        raise sys.modules['e2b'].NotFoundException(f'process with pid {pid} not found')

    return types.SimpleNamespace(run=start, list=lambda **options: [], connect=forgotten)


# How an E2B exec script pipes its program's stdout into the copy it keeps.
_E2B_COPY = re.escape(
    """ | /bin/sh -c 'exec 2>/dev/null; /usr/bin/tee -- "$0"; """
    """echo $? $(/usr/bin/wc -c <"$0") >"$0.done"' """
)


def e2b_program(script: str) -> str:
    """Return the program call an E2B exec *script* runs, as E2BSandbox.exec built it."""
    found = re.search(rf'\nexec 3>&1\n\{{ (.*){_E2B_COPY}\S+\.out; exit ', script, re.S)
    assert found, script
    return found[1]


def test_modal_blocks_network_and_maps_results(monkeypatch: pytest.MonkeyPatch) -> None:
    created: dict = {}

    class Process:
        stdout = types.SimpleNamespace(read=lambda: 'out')
        stderr = types.SimpleNamespace(read=lambda: 'err')

        def wait(self) -> int:
            return 3

    class Sandbox:
        object_id = 'sb-1'
        filesystem = types.SimpleNamespace(write_bytes=lambda data, path: created.update(w=path))

        @staticmethod
        def create(*args: str, **kwargs: object) -> 'Sandbox':
            created.update(args=args, **kwargs)
            return Sandbox()

        def exec(self, *args: str, **kwargs: object) -> Process:
            created.setdefault('execs', []).append(args)
            return Process()

        def terminate(self) -> None:
            created['terminated'] = True

    _install(monkeypatch, 'modal', {
        'App': types.SimpleNamespace(lookup=lambda name, create_if_missing: name),
        'Image': types.SimpleNamespace(
            debian_slim=lambda python_version: 'image', from_registry=lambda tag: f'reg:{tag}'
        ),
        'Sandbox': Sandbox,
        'exception': types.SimpleNamespace(Error=Exception),
    })  # fmt: skip
    monkeypatch.delitem(sys.modules, 'deepgym.sandboxes.modal.sandbox', raising=False)
    module = importlib.import_module('deepgym.sandboxes.modal.sandbox')

    box = module.ModalSandbox()
    assert created['block_network'] is True and created['args'] == ('sleep', 'infinity')
    assert created['image'] == 'image'
    assert box.exec('false') == ExecResult(3, 'outerr')
    box.upload(b'x', '/a/b/c.txt')
    assert box.delete() is True
    assert created['execs'][-1][:2] == ('/bin/sh', '-c')
    assert 'mkdir -p /a/b' in created['execs'][-1][2]
    assert created['w'] == '/a/b/c.txt' and created['terminated']
    registry = module.ModalSandbox('python:3.11-slim')
    assert created['image'] == 'reg:python:3.11-slim'
    for booted, name in ((box.booted_image(), None), (registry.booted_image(), 'python:3.11-slim')):
        assert (booted.name, booted.digest) == (name, None) and booted.unavailable

    def refuse() -> None:
        raise RuntimeError('Modal is unavailable')

    box._sandbox.terminate = refuse
    assert box.delete() is False


def test_e2b_runs_as_root_offline_and_maps_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    class ExitError(Exception):
        exit_code, stdout, stderr = 2, 'o', 'e'

    class SlowError(Exception):
        pass

    class GoneError(SlowError):
        pass

    class UnreachableError(SlowError):
        pass

    seen: dict = {}

    class Commands:
        def run(self, cmd: str, **kwargs: object) -> object:
            cmd = e2b_program(cmd)
            seen.update(kwargs, cmd=cmd)
            if cmd.endswith('fail'):
                raise ExitError()
            if cmd.endswith('slow'):
                raise SlowError()
            if cmd.endswith('gone'):
                raise GoneError()
            if cmd.endswith('unreachable'):
                raise UnreachableError()
            return types.SimpleNamespace(exit_code=0, stdout='ok', stderr='')

    class Client:
        sandbox_id = 'e2b-1'
        commands = e2b_commands(Commands().run)
        default_template = 'base'

        @staticmethod
        def create(**kwargs: object) -> 'Client':
            seen['create'] = kwargs
            return Client()

        def kill(self, **options: object) -> bool:
            if seen.get('kill_fails'):
                raise ConnectionError('E2B API unreachable')
            return False  # E2B's answer for a sandbox that is already gone

        def get_info(self, **options: object) -> types.SimpleNamespace:
            return types.SimpleNamespace(state='paused' if 'gone' in seen['cmd'] else 'running')

    _install(monkeypatch, 'e2b', {
        'ALL_TRAFFIC': '0.0.0.0/0',
        'Sandbox': Client,
        'CommandExitException': ExitError,
        'SandboxException': type('SandboxException', (Exception,), {}),
        'TimeoutException': SlowError,
        'SandboxNotRunningException': GoneError,
        'SandboxUnreachableException': UnreachableError,
        **e2b_missing(),
    })  # fmt: skip
    module = e2b_sandbox_module(monkeypatch)

    box = module.E2BSandbox()
    assert seen['create']['allow_internet_access'] is False
    assert box.exec('ok') == ExecResult(0, 'ok') and seen['user'] == 'root'
    box.exec('ok', env={'PATH': '', 'LANG': 'C'})
    assert seen['envs'] == {'PATH': '', 'LANG': 'C', 'POSIXLY_CORRECT': '1'}
    assert box.exec('fail') == ExecResult(2, 'oe')
    # E2B giving up before the deadline is its own failure, not the command outrunning it.
    with pytest.raises(SandboxError, match="before the command's 1s deadline") as early:
        box.exec('slow', timeout=1)
    assert isinstance(early.value.__cause__, SlowError)  # E2B's error: no verdict
    # The sandbox kills the command at its deadline; the SDK only waits a little longer.
    assert seen['cmd'] == '/usr/bin/timeout --kill-after=2 1 /bin/sh -c slow'
    assert seen['timeout'] > 1
    with pytest.raises(SandboxDiedError, match='stopped running'):
        box.exec('gone', timeout=1)
    with pytest.raises(SandboxError, match='stopped answering') as unreachable:
        box.exec('unreachable', timeout=1)
    assert not isinstance(unreachable.value, SandboxDiedError)
    named = module.E2BSandbox('my-template')
    assert seen['create']['template'] == 'my-template'
    assert [box.booted_image().name, named.booted_image().name] == ['base', 'my-template']
    assert box.booted_image().digest is None and box.booted_image().unavailable
    assert box.delete() is True
    seen['kill_fails'] = True
    assert box.delete() is False


def test_e2b_takes_write_access_off_roots_path_as_it_boots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E2B's template build leaves /usr/local, and its own daemon in /usr/bin, writable by
    every user. Sessions refuse such a PATH, so the sandbox closes it before anything runs."""

    class ExitError(Exception):
        exit_code, stdout, stderr = 1, '', "chmod: changing permissions of '/usr/bin': denied"

    ran: list[tuple[object, str]] = []
    state = {'seal_fails': False, 'killed': 0}

    class Commands:
        def run(self, cmd: str, **kwargs: object) -> object:
            ran.append((kwargs['user'], e2b_program(cmd)))
            if state['seal_fails']:
                raise ExitError()
            return types.SimpleNamespace(exit_code=0, stdout='', stderr='')

    class Client:
        sandbox_id = 'e2b-1'
        commands = e2b_commands(Commands().run)

        @staticmethod
        def create(**kwargs: object) -> 'Client':
            return Client()

        def kill(self, **options: object) -> bool:
            state['killed'] += 1
            return True

    _install(monkeypatch, 'e2b', {
        'Sandbox': Client,
        'ALL_TRAFFIC': '0.0.0.0/0',
        'CommandExitException': ExitError,
        'SandboxException': type('SandboxException', (Exception,), {}),
        'TimeoutException': type('SlowError', (Exception,), {}),
        'SandboxNotRunningException': type('NotRunningError', (Exception,), {}),
        'SandboxUnreachableException': type('UnreachableError', (Exception,), {}),
        **e2b_missing(),
    })  # fmt: skip
    module = e2b_sandbox_module(monkeypatch)

    module.E2BSandbox().exec('ls')

    (user, seal), (_, first_command) = ran
    assert user == 'root' and 'chmod -R go-w "$folder" || exit 1' in seal
    assert f'for folder in /usr/local {" ".join(TRUSTED_PATH.split(":"))};' in seal
    assert first_command == '/bin/sh -c ls' and state['killed'] == 0

    # A sandbox that can't be sealed is deleted, never handed out.
    state['seal_fails'] = True
    with pytest.raises(SandboxError, match='Could not seal E2B sandbox e2b-1: chmod: .*denied'):
        module.E2BSandbox()
    assert state['killed'] == 1


@pytest.mark.skipif(not Path('/usr/bin/timeout').exists(), reason='needs /usr/bin/timeout')
def test_e2b_timeout_kills_the_command_and_its_children(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """E2B's timeout kills only a command's shell, so exec has to kill what it started."""

    class SlowError(Exception):
        pass

    class ExitError(Exception):
        def __init__(self, stdout: str, stderr: str, exit_code: int) -> None:
            super().__init__(exit_code)
            self.stdout, self.stderr, self.exit_code = stdout, stderr, exit_code

    class Commands:
        """Run commands with bash -c, and a timeout that, as E2B's does, leaves what they
        started running."""

        def run(self, cmd: str, *, timeout: float, **kwargs: object) -> object:
            proc = subprocess.Popen(
                ['/bin/bash', '-c', cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
            try:
                stdout, stderr = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                raise SlowError('context deadline exceeded') from exc
            if proc.returncode:
                raise ExitError(stdout, stderr, proc.returncode)
            return types.SimpleNamespace(exit_code=0, stdout=stdout, stderr=stderr)

    class Client:
        sandbox_id = 'e2b-local'
        commands = e2b_commands(Commands().run)

        @staticmethod
        def create(**kwargs: object) -> 'Client':
            return Client()

    _install(monkeypatch, 'e2b', {
        'ALL_TRAFFIC': '0.0.0.0/0',
        'Sandbox': Client,
        'CommandExitException': ExitError,
        'SandboxException': type('SandboxException', (Exception,), {}),
        'TimeoutException': SlowError,
        'SandboxNotRunningException': type('NotRunningError', (SlowError,), {}),
        'SandboxUnreachableException': type('UnreachableError', (SlowError,), {}),
        **e2b_missing(),
    })  # fmt: skip
    module = e2b_sandbox_module(monkeypatch)
    # These commands run on this machine: the boot command must not change its folders, and
    # their records go in a folder of the test's.
    monkeypatch.setattr(module, 'SEAL', 'true')
    records = str(tmp_path / 'records')
    monkeypatch.setattr(sys.modules['deepgym.sandboxes.e2b.exec_output'], 'RECORDS', records)
    marker = shlex.quote(str(tmp_path / 'still-running'))

    with pytest.raises(SandboxTimeoutError):
        module.E2BSandbox().exec(f'(sleep 2; touch {marker}) & sleep 2; touch {marker}', timeout=1)
    time.sleep(3)

    assert not (tmp_path / 'still-running').exists()


# ---------------------------------------------------------------------------
# Judge and sessions on any provider
# ---------------------------------------------------------------------------

_JOB = JudgeJob.for_environment(Environment(task='t', verifier_code='return 1.0'), '')


def test_judge_fails_closed_when_it_cannot_go_offline() -> None:
    box = FakeSandbox(
        network_blocked=False, answers=[('useradd', '0 999 987 /usr/bin/python3 0 -cap_0')]
    )
    with pytest.raises(SandboxError, match='network'):
        run_judge_in_sandbox(box, _JOB)


def test_judge_trusts_a_provider_that_blocks_the_network() -> None:
    box = FakeSandbox(
        network_blocked=True,
        answers=[
            ('useradd', '0 999 987 /usr/bin/python3 0 -cap_0'),
            ('DEEPGYM_LIMIT', '{"score": 1.0, "passed": true}'),
        ],
    )
    assert run_judge_in_sandbox(box, _JOB).verifier_result.score == 1.0


# agent and verifier uid/gid; 0 and '- -': no sudo, so no solver and no deepgym_solution
# for verifiers; the setpriv, nsenter and sudo paths; the capabilities to take away, for a kernel
# with two; then the work directory as realpath prints it.
_USERS = (
    'useradd',
    '997 997 996 996 0 - - /usr/bin/setpriv /usr/bin/nsenter /usr/bin/sudo -cap_0,-cap_1\n'
    '/tmp/deepgym',
)


def provider_box(
    monkeypatch: pytest.MonkeyPatch, provider: str, egress: Sequence[str] = ()
) -> tuple[object, FakeSandbox, dict]:
    """Open a Modal or E2B sandbox on a stand-in SDK whose commands a FakeSandbox answers.

    Returns:
        The sandbox, the fake that answers it, and the options its SDK created it with.
    """
    fake = FakeSandbox(network_blocked=not egress, answers=[_USERS])
    created: dict = {}

    def ran(command: str) -> types.SimpleNamespace:
        result = fake.exec(command)
        return types.SimpleNamespace(exit_code=result.exit_code, stdout=result.output, stderr='')

    def modal_exec(*args: str, **kwargs: object) -> types.SimpleNamespace:
        result = ran(args[2])
        return types.SimpleNamespace(
            stdout=types.SimpleNamespace(read=lambda: result.stdout),
            stderr=types.SimpleNamespace(read=lambda: ''),
            wait=lambda: result.exit_code,
        )

    if provider == 'e2b':
        client = types.SimpleNamespace(
            sandbox_id='e2b-1',
            kill=lambda **options: True,
            commands=e2b_commands(lambda script, **kwargs: ran(e2b_program(script))),
            files=types.SimpleNamespace(
                write=lambda path, content, **options: fake.upload(content, path),
                write_files=lambda files, **options: [
                    fake.upload(file['data'], file['path']) for file in files
                ],
            ),
        )
        errors = (
            'CommandExitException',
            'SandboxException',
            'TimeoutException',
            'SandboxNotRunningException',
            'SandboxUnreachableException',
        )
        _install(monkeypatch, 'e2b', {
            'ALL_TRAFFIC': '0.0.0.0/0',
            'Sandbox': types.SimpleNamespace(create=lambda **kw: created.update(kw) or client),
            **{name: type(name, (Exception,), {}) for name in errors},
            **e2b_missing(),
        })  # fmt: skip
    else:
        client = types.SimpleNamespace(
            object_id='sb-1',
            exec=modal_exec,
            filesystem=types.SimpleNamespace(
                write_bytes=lambda data, path: fake.upload(data, path)
            ),
        )
        _install(monkeypatch, 'modal', {
            'App': types.SimpleNamespace(lookup=lambda name, create_if_missing: name),
            'Image': types.SimpleNamespace(debian_slim=lambda python_version: 'image'),
            'Sandbox': types.SimpleNamespace(create=lambda *a, **kw: created.update(kw) or client),
            'exception': types.SimpleNamespace(Error=Exception),
            'OutboundRoute': types.SimpleNamespace(
                tls=lambda domains: ('tls', domains),
                any=lambda: types.SimpleNamespace(block=lambda: ('any', 'block')),
            ),
            'OutboundPolicy': lambda routes: routes,
        })  # fmt: skip
    if provider == 'e2b':
        return e2b_sandbox_module(monkeypatch).E2BSandbox(egress=egress), fake, created
    monkeypatch.delitem(sys.modules, 'deepgym.sandboxes.modal.sandbox', raising=False)
    module = importlib.import_module('deepgym.sandboxes.modal.sandbox')
    return module.ModalSandbox(egress=egress), fake, created


_NETWORK_OPTIONS = {'allow_internet_access', 'network', 'block_network', 'outbound_policy'}


@pytest.mark.parametrize(
    ('provider', 'blocked', 'allowlisted'),
    [
        (
            'e2b',
            {'allow_internet_access': False, 'network': None},
            {
                'allow_internet_access': None,
                'network': {'allow_out': ['api.example.com'], 'deny_out': ['0.0.0.0/0']},
            },
        ),
        (
            'modal',
            {'block_network': True},
            {'outbound_policy': [('tls', ['api.example.com']), ('any', 'block')]},
        ),
    ],
)
def test_provider_blocks_all_egress_but_the_hosts_it_is_given(
    monkeypatch: pytest.MonkeyPatch, provider: str, blocked: dict, allowlisted: dict
) -> None:
    offline, _, created = provider_box(monkeypatch, provider)
    assert {key: created[key] for key in created.keys() & _NETWORK_OPTIONS} == blocked
    assert offline.network_blocked is True

    online, _, created = provider_box(monkeypatch, provider, ('api.example.com',))
    assert {key: created[key] for key in created.keys() & _NETWORK_OPTIONS} == allowlisted
    if provider == 'modal':
        # modal 1.6, the newest that installs on Python 3.10, can only block everything.
        monkeypatch.delattr(sys.modules['modal'], 'OutboundRoute')
        with pytest.raises(SandboxError, match='needs modal 1.7 or newer, which needs Python'):
            type(online)(egress=('api.example.com',))
        assert type(online)().network_blocked is True
    # Online, so a session must put untrusted code in its own offline namespace.
    assert online.network_blocked is False
    # The class still says what a sandbox opened without egress does.
    assert type(online).network_blocked is True


def test_open_sandbox_gives_egress_only_to_providers_that_allowlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[tuple] = []
    monkeypatch.setattr(
        'deepgym.sandboxes.sandbox_class',
        lambda provider: lambda *args: opened.append((provider, *args)) or FakeSandbox(True, []),
    )

    for provider in ('docker', 'apple', 'modal', 'e2b'):
        open_sandbox(provider, 'image', ('api.example.com',))
    open_sandbox('e2b', 'image')

    assert opened == [
        ('docker', 'image'),
        ('apple', 'image'),
        ('modal', 'image', ('api.example.com',)),
        ('e2b', 'image', ('api.example.com',)),
        ('e2b', 'image'),
    ]


def test_session_close_raises_when_the_provider_cannot_delete() -> None:
    box = FakeSandbox(network_blocked=True, answers=[_USERS])
    backend = SandboxBackend(box)

    box.delete_result = False
    with pytest.raises(SandboxError, match='Could not delete'):
        backend.close()

    box.delete_result = None  # a provider written before delete() returned a status
    backend.close()


def test_daytona_delete_reports_failures_but_not_missing_sandboxes() -> None:
    class NotFoundError(Exception):
        status_code = 404

    outcomes = iter([RuntimeError('Daytona API down'), NotFoundError('no such sandbox'), None])

    class Client:
        def delete(self, sandbox: object, wait: bool = False) -> None:
            outcome = next(outcomes)
            if outcome is not None:
                raise outcome

    box = types.SimpleNamespace(id='sb-1')
    assert cleanup_sandbox(box, Client()) is False
    assert cleanup_sandbox(box, Client()) is True
    assert cleanup_sandbox(box, Client()) is True


def test_daytona_sweep_deletes_a_sandbox_daytona_finishes_after_a_failed_create() -> None:
    """A create the client gave up on can finish on Daytona later, and Daytona refuses to
    delete a sandbox still being created: the sweep keeps looking until the delete lands."""
    pytest.importorskip('daytona')
    box = types.SimpleNamespace(id='late')
    listings = iter([[], [box], [box]])  # not listed yet, then being created, then started
    deletes = iter([RuntimeError('409: sandbox is being created'), None])
    deleted: list[str] = []

    class Client:
        def list(
            self, query: object, request_timeout: float | None = None
        ) -> list[types.SimpleNamespace]:
            return next(listings)

        def delete(self, sandbox: types.SimpleNamespace, wait: bool = False) -> None:
            if (outcome := next(deletes)) is not None:
                raise outcome
            deleted.append(sandbox.id)

    assert sweep_labelled(Client(), {'deepgym_sandbox': 'x'}, seconds=5, every=0) is True
    assert deleted == ['late']

    class Empty:
        def list(
            self, query: object, request_timeout: float | None = None
        ) -> list[types.SimpleNamespace]:
            return []

    # A create that never allocated anything leaves nothing to delete, and no warning.
    assert sweep_labelled(Empty(), {'deepgym_sandbox': 'y'}, seconds=0, every=0) is None


def started(command: str) -> str:
    """What a session's *command* starts once root's shell is in the work directory."""
    return command.partition(' && unset OLDPWD || exit\n')[2]


def test_session_runs_as_agent_and_joins_netns_only_when_needed() -> None:
    blocked = FakeSandbox(network_blocked=True, answers=[_USERS])
    SandboxBackend(blocked).exec('ls', timeout=5)
    assert started(blocked.commands[-1]).startswith('/usr/bin/setpriv --reuid=997 --regid=997')
    assert '--no-new-privs' in blocked.commands[-1]

    open_ = FakeSandbox(network_blocked=False, answers=[_USERS])
    SandboxBackend(open_).exec('ls', timeout=5)
    assert any('mount --bind /proc/$pid/ns/net /opt/deepgym-netns' in c for c in open_.commands)
    assert started(open_.commands[-1]).startswith(_CONTAINED_AGENT_PREFIX)


def test_contained_agent_commands_enter_the_work_directory_as_the_agent() -> None:
    """Joining the agent's mount namespace moves a process to its root, so commands meant for
    the work directory change back to it inside, after the drop to the agent: root never
    follows a link the agent put there."""
    box = FakeSandbox(network_blocked=False, answers=[_USERS])
    backend = SandboxBackend(box)
    backend.exec('ls', timeout=5)
    backend.exec_input('cat', 'data', timeout=5)
    for command in (started(box.commands[-2]), box.commands[-1]):
        drop = command.index('/usr/bin/setpriv --reuid=997')
        enter = command.index(' -- /usr/bin/env --chdir=/tmp/deepgym ')
        assert command.index('--mount=/opt/deepgym-staging/agent-processes/mnt') < drop < enter


def _verifier_run(box: FakeSandbox) -> str:
    """The last command *box* ran that runs a verifier (it has the stderr wrapper's marker);
    the stand-in prints nothing for it, so a check of the room left may follow."""
    return next(command for command in reversed(box.commands) if 'deepgym-stderr-' in command)


def test_session_verifier_runs_as_its_own_user_from_a_private_file() -> None:
    box = FakeSandbox(network_blocked=True, answers=[_USERS])
    SandboxBackend(box).verify('print(1)', timeout=5)
    script = box.uploads[-1]
    assert script.startswith('/opt/deepgym-verifier/') and script.endswith('.py')
    command = _verifier_run(box)
    assert command.startswith('/usr/bin/env -i ')
    assert '/usr/bin/setpriv --reuid=996 --regid=996' in command
    assert f'python3 -I {script} 2>"$err"' in command
    assert 'print(1)' not in command


def test_session_verifier_keeps_stderr_apart_from_stdout() -> None:
    box = FakeSandbox(network_blocked=True, answers=[_USERS])
    answer = box.exec

    def exec_(command: str, **kwargs: object) -> ExecResult:
        found = re.search(r'deepgym-stderr-\w+', command)
        if found is None:
            return answer(command, **kwargs)
        # What a provider hands back for the wrapped verifier: stdout, then the marker line.
        return ExecResult(0, f'{_FAIL}\n\n{found[0]} {base64.b64encode(_PASS.encode()).decode()}')

    box.exec = exec_  # type: ignore[method-assign]
    assert SandboxBackend(box).verify('print(1)', timeout=5) == (0, f'{_FAIL}\n', _PASS)


def test_session_verifier_has_its_own_home_and_the_agents_by_name() -> None:
    box = FakeSandbox(network_blocked=True, answers=[_USERS])
    SandboxBackend(box).verify('print(1)', timeout=5)

    variables = shlex.split(_verifier_run(box))[2:]
    assert 'HOME=/opt/deepgym-verifier' in variables
    assert 'HOME=/home/dgagent' not in variables
    assert 'DEEPGYM_AGENT_HOME=/home/dgagent' in variables


def test_the_final_reply_reaches_the_verifiers_folder_before_the_verifier_runs() -> None:
    """Root puts it where the verifier reads and the agent can't enter, and names it."""
    box = FakeSandbox(network_blocked=True, answers=[_USERS])
    uploads: list[tuple[str, bytes]] = []
    box.upload = lambda content, path: uploads.append((path, content))  # type: ignore[method-assign]
    env = MultiTurnEnvironment(task='t', final_verifier_code='print(1.0)')
    session = Session(env, SandboxBackend(box))
    session.start()
    session.reply('Schmidt')
    with contextlib.suppress(VerifierError):
        session.score()

    (reply, text), (script, _) = uploads[-2:]
    assert (reply, text) == ('/opt/deepgym-verifier/final_reply.txt', b'Schmidt')
    assert script.startswith('/opt/deepgym-verifier/') and script.endswith('.py')
    assert f'DEEPGYM_FINAL_REPLY={reply}' in shlex.split(_verifier_run(box))


def test_session_write_file_is_staged_then_written_as_agent() -> None:
    box = FakeSandbox(network_blocked=True, answers=[_USERS])
    SandboxBackend(box).write_file('a/b.py', b'x')
    staged = box.uploads[-1]
    assert staged.startswith('/opt/deepgym-staging/')
    assert box.commands[-1].startswith('/usr/bin/env -i ')
    assert '/usr/bin/setpriv --reuid=997' in box.commands[-1]
    assert f'< {staged}' in box.commands[-1] and '/tmp/deepgym/a/b.py' in box.commands[-1]


# What LISTING_SCRIPT prints for two files, before its count line.
_LISTED = '["/tmp/deepgym/out.txt", 6, 17]\n["/home/dgagent/Desktop/sheet.xlsx", 2048, 18]\n'


def test_session_lists_the_work_directory_and_the_agents_home_as_root() -> None:
    listing = ('os.fwalk', f'{_LISTED}{{"files": 2}}\n')
    box = FakeSandbox(network_blocked=True, answers=[_USERS, listing])
    backend = SandboxBackend(box)

    files = backend.list_files()

    assert files == {
        '/tmp/deepgym/out.txt': FileStat(6, 17),
        '/home/dgagent/Desktop/sheet.xlsx': FileStat(2048, 18),
    }
    assert Session(MultiTurnEnvironment(task='t'), backend).list_files() == files
    assert box.commands[-1].startswith('/usr/bin/env -i ')
    assert shlex.split(box.commands[-1])[-1] == (
        f'python3 -I -S -c {shlex.quote(LISTING_SCRIPT)} /tmp/deepgym /home/dgagent'
    )


@pytest.mark.parametrize(
    ('exit_code', 'output', 'message'),
    [
        (1, 'PermissionError: [Errno 13] Permission denied', 'The file listing exited 1'),
        (0, _LISTED, 'Could not read the file listing'),
    ],
    ids=['failed', 'cut'],
)
def test_a_file_listing_that_failed_or_came_back_cut_is_an_error(
    exit_code: int, output: str, message: str
) -> None:
    """A listing without its count line lost files on the way: an error, never a short list."""
    box = FakeSandbox(network_blocked=True, answers=[_USERS])
    backend = SandboxBackend(box)
    box.exec = lambda command, **kwargs: ExecResult(exit_code, output)  # type: ignore[method-assign]

    with pytest.raises(SandboxError, match=message):
        backend.list_files()


@pytest.mark.parametrize('status', [401, 403])
def test_a_step_verifier_upload_the_provider_refuses_has_no_verdict(status: int) -> None:
    """Our credentials failing while we upload trusted verifier code is never the agent's."""
    box = FakeSandbox(network_blocked=True, answers=[_USERS])
    env = MultiTurnEnvironment(task='t', max_steps=3, step_verifier_code='print(1.0)')
    session = Session(env, SandboxBackend(box))
    session.start()
    request = httpx.Request('PUT', 'https://provider.test/files')
    refused = httpx.HTTPStatusError(
        'refused', request=request, response=httpx.Response(status, request=request)
    )

    def upload(content: bytes, path: str) -> None:
        if path.startswith('/opt/deepgym-verifier/'):
            raise refused

    box.upload = upload  # type: ignore[method-assign]
    with pytest.raises(VerifierUploadError, match='Could not upload the verifier'):
        session.step(Action(action_type='bash', content='echo hi'))

    result = session.score()
    assert session.done and (result.score, result.has_verdict) == (0.0, False)


@pytest.mark.parametrize('ids', ['0 997 996 996', '997 997 996 0'], ids=['agent', 'group'])
def test_session_refuses_root_ids_for_its_users(ids: str) -> None:
    output = (
        f'{ids} 0 - - /usr/bin/setpriv /usr/bin/nsenter /usr/bin/sudo -cap_0,-cap_1\n/tmp/deepgym'
    )
    box = FakeSandbox(network_blocked=True, answers=[('useradd', output)])
    with pytest.raises(SandboxError, match='root'):
        SandboxBackend(box)
    assert box.deleted


def test_session_setup_requires_ids_no_other_account_holds() -> None:
    """Setup proves each session user's uid and gid are that account's alone and its only
    group (an allowlist of one), rather than only ruling out root."""
    box = FakeSandbox(network_blocked=True, answers=[_USERS])
    SandboxBackend(box)
    setup = next(c for c in box.commands if 'useradd' in c)
    assert setup.count('getent passwd') == 2 and 'getent group' in setup
    assert 'id -Gn' in setup


def test_session_hardens_its_directories_against_symlinks_and_stale_modes() -> None:
    """Every harness directory is created through a helper that refuses a symlink or a
    redirected path and forces root ownership and the mode, which mkdir -p -m would leave."""
    box = FakeSandbox(network_blocked=True, answers=[('useradd', _DAYTONA_USERS[1])])
    SandboxBackend(box)
    setup = next(c for c in box.commands if 'useradd' in c)
    assert 'is a symlink' in setup and 'resolves elsewhere' in setup
    assert 'mkdir -p -m' not in setup
    for directory in ('/opt/deepgym-staging', '/opt/deepgym-verifier', '/opt/deepgym-runtime'):
        assert f'harden {directory}' in setup


def test_session_verifier_has_a_folder_of_its_own_for_notes() -> None:
    """By them the end of one process of the agent's code spares the others at work."""
    box = FakeSandbox(network_blocked=True, answers=[('useradd', _DAYTONA_USERS[1])])
    env = SandboxBackend(box)._runtime_env
    notes = env['DEEPGYM_NOTES']
    setup = next(c for c in box.commands if 'useradd' in c)
    assert f'harden {notes} 700; chown dgverifier {notes}\n' in setup
    assert f': > {notes}/.told; chown dgverifier {notes}/.told\n' in setup
    # Only root can write the folder that a verifier loads deepgym_solution from.
    assert f'ln -sfn {notes}/.told {PurePosixPath(env["DEEPGYM_RUNTIME"]).parent}/.told\n' in setup
    assert setup.index('harden /opt/deepgym-verifier 750') < setup.index(f'harden {notes} ')


def test_session_verifiers_load_the_runtime_from_a_folder_that_only_root_writes() -> None:
    box = FakeSandbox(network_blocked=True, answers=[('useradd', _DAYTONA_USERS[1])])
    folder = PurePosixPath(SandboxBackend(box)._runtime_env['DEEPGYM_RUNTIME']).parent
    setup = next(c for c in box.commands if 'useradd' in c)
    assert f'harden {folder} 755\n' in setup
    assert not re.search(rf'ch(own|grp|mod) [^;\n]*{folder}', setup)


def test_session_solver_rule_is_checked_installed_whole_and_pinned() -> None:
    """The verifier's sudo drops fully to the solver (groups cleared, no-new-privs, empty
    bounding set), and the rule is checked by visudo and renamed into place, never written
    where sudo reads it."""
    box = FakeSandbox(network_blocked=True, answers=[('useradd', _DAYTONA_USERS[1])])
    backend = SandboxBackend(box)
    setup = next(c for c in box.commands if 'useradd' in c)
    assert '> /etc/sudoers.d/deepgym' not in setup
    assert 'visudo -cqf' in setup and '/etc/sudoers.d/deepgym' in setup
    assert (
        'NOPASSWD: %s --reuid=%s --regid=%s --clear-groups --inh-caps=%s '
        '--bounding-set=%s --no-new-privs -- *' in setup
    )
    prefix = json.loads(backend._runtime_env['DEEPGYM_ISOLATION'])['prefix']
    assert prefix == [
        '/usr/bin/sudo', '-n', '-u', 'root', '--', '/usr/bin/setpriv', '--reuid=995',
        '--regid=985', '--clear-groups', '--inh-caps=-cap_0,-cap_1',
        '--bounding-set=-cap_0,-cap_1', '--no-new-privs', '--',
    ]  # fmt: skip


def test_session_proves_the_trusted_path_sealed_once_at_setup() -> None:
    """Setup checks every folder on TRUSTED_PATH as root once the agent owns its work
    directory, before the agent runs anything, and never again: a sealed path can't change
    mid-episode, so nothing the agent does turns its episode into no verdict."""
    box = FakeSandbox(network_blocked=False, answers=[_USERS])
    backend = SandboxBackend(box)
    backend.exec('chmod 777 /usr/local/bin', timeout=5)
    backend.write_file('date', b'#!/bin/sh\n')
    backend.verify('print(1)', timeout=5)
    checks = [i for i, c in enumerate(box.commands) if _SEALED_NEEDLE in c]
    handover = next(i for i, c in enumerate(box.commands) if 'chown -R dgagent:' in c)
    agents_first = next(i for i, c in enumerate(box.commands) if 'chmod 777' in c)
    assert len(checks) == 1 and handover < checks[0] == agents_first - 1
    folders = ' '.join(TRUSTED_PATH.split(':'))
    check = f'\npython3 -I -c {shlex.quote(_SEALED_PATH_CHECK)} --agent 997 997 {folders} && {{ '
    assert check in shlex.split(box.commands[checks[0]])[-1]


@pytest.mark.parametrize(
    ('exit_code', 'output'),
    [
        (1, 'root would run what others can change: /usr/local/bin is owned by uid 0'),
        (127, 'python3: not found'),
        (0, ''),
        (0, 'sealed\nsealed'),
        (0, 'unsealed'),
        (0, 'sealed\n[]'),
        (0, '{"programs": []}\nsealed'),
        (1, 'sealed\n{"programs": []}'),
    ],
    ids=['unsealed', 'no-python', 'silent', 'garbled', 'other-word', 'more', 'before', 'failed'],
)
def test_session_refuses_the_sandbox_unless_the_check_passes_cleanly(
    exit_code: int, output: str
) -> None:
    """Anything but a clean pass refuses the sandbox at setup (no verdict, nothing run as
    the agent), as the check failed or couldn't be read."""
    box = FakeSandbox(network_blocked=True, answers=[_USERS])
    answer = box.exec

    def exec_(command: str, **kwargs: object) -> ExecResult:
        if _SEALED_NEEDLE in command:
            box.commands.append(command)
            return ExecResult(exit_code, output)
        return answer(command, **kwargs)

    box.exec = exec_  # type: ignore[method-assign]
    with pytest.raises(SandboxError, match='Refusing the sandbox'):
        SandboxBackend(box)
    assert box.deleted
    assert _SEALED_NEEDLE in box.commands[-1]


def test_session_closes_sandbox_when_setup_fails() -> None:
    box = FakeSandbox(network_blocked=True, answers=[])
    box.exec = lambda command, **kw: ExecResult(1, 'setpriv missing')  # type: ignore[method-assign]
    with pytest.raises(SandboxError, match='^Could not prepare the sandbox: '):
        SandboxBackend(box)
    assert box.deleted


def test_async_daytona_judge_fails_closed_when_it_cannot_go_offline() -> None:
    import asyncio

    from deepgym.async_core import AsyncDeepGym

    class Process:
        async def exec(self, command: str, **kwargs: object) -> object:
            return types.SimpleNamespace(exit_code=0, result='0 999 987 /usr/bin/python3 0 -cap_0')

    class Files:
        async def upload_file(self, content: bytes, path: str) -> None:
            pass

    sandbox = types.SimpleNamespace(process=Process(), fs=Files())
    client = AsyncDeepGym(mode='local')
    with pytest.raises(SandboxError, match='network'):
        asyncio.run(client._run_judge(sandbox, _JOB))


@pytest.mark.parametrize('use_async', [False, True], ids=['sync', 'async'])
def test_judge_refuses_to_run_as_the_solver(use_async: bool) -> None:
    """An image whose default user is already the solver account would hand the judge's
    private tree to the solution: no verdict, before the solution runs."""
    as_solver = (
        '999 999 987 /usr/bin/python3 1 -cap_0'  # judge uid, solver uid and gid, python, netns
    )
    if use_async:
        from deepgym.async_core import AsyncDeepGym

        class Process:
            async def exec(self, command: str, **kwargs: object) -> object:
                assert 'DEEPGYM_LIMIT' not in command, 'the verifier must not run'
                return types.SimpleNamespace(exit_code=0, result=as_solver)

        client = AsyncDeepGym(mode='local')
        run = lambda: asyncio.run(client._run_judge(_async_daytona_box(Process()), _JOB))  # noqa: E731
    else:
        box = FakeSandbox(network_blocked=True, answers=[('useradd', as_solver)])
        run = lambda: run_judge_in_sandbox(box, _JOB)  # noqa: E731

    with pytest.raises(SandboxError, match='same user'):
        run()
    if not use_async:
        assert not any('DEEPGYM_LIMIT' in command for command in box.commands)


def _moved_in(job: JudgeJob, folder: Path) -> Path:
    """The files of *job* below *folder*, as root moves them into a sandbox under umask 0077."""
    root = folder / 'deepgym'
    for name, mode in {'judge': 0o700, 'runtime': 0o755, 'solution': 0o755, 'tmp': 0o711}.items():
        (root / name).mkdir(parents=True)
        (root / name).chmod(mode)
    for content, path in sandbox_uploads(job):
        target = Path(path.replace(SANDBOX_ROOT, str(root)))
        target.write_bytes(content)
        target.chmod(0o600)
    return root


def test_solver_can_read_its_solution_and_runtime_under_a_strict_umask(tmp_path: Path) -> None:
    """A sudoer image with ``Defaults umask=0077`` leaves every file root moves into place
    0600, root's alone: the solver couldn't start its solution or the runtime, and an honest
    answer judged on its output would score 0. The judge's own files stay private."""
    root = _moved_in(_JOB, tmp_path)
    # The judge command as root runs it (true stands in for the verifier's Python).
    command, _ = sandbox_judge(_JOB, '0 999 987 /usr/bin/true 1 -cap_0')
    script = f'umask 077; {command.replace(SANDBOX_ROOT, str(root))}'
    subprocess.run(['/bin/sh', '-c', script], check=True)

    def mode(path: Path) -> int:
        return path.stat().st_mode & 0o777

    assert mode(root / 'runtime' / RUNTIME_FILE) == mode(root / 'solution' / 'solution.py') == 0o644
    assert (mode(root / 'judge'), mode(root / 'judge' / 'verifier.py')) == (0o700, 0o600)


_SAYS_WHAT_IT_HAS = """import os, time
print(float(os.environ['DEEPGYM_DEADLINE']) - time.time())
"""


def _has(command: str) -> float:
    """What the verifier that *command* starts has of its limit. It starts at the end of a second,
    and the provider passes on none of the variables that it is given."""
    time.sleep((0.9 - time.time()) % 1)
    said = subprocess.run(
        ['/bin/sh', '-c', command], env={}, check=True, capture_output=True, text=True
    )
    return float(said.stdout.split()[0])


def test_a_run_has_its_whole_limit_and_no_more(tmp_path: Path) -> None:
    """A sandbox's shell tells the time in whole seconds. The deadline that it made took up to one
    of them away, most of it at the end of a second."""
    verifier = prepare_verifier(_SAYS_WHAT_IT_HAS, 'script')
    job = JudgeJob(verifier=verifier, solution='', timeout=3, stretch=6)
    root = _moved_in(job, tmp_path)
    command, _ = sandbox_judge(job, f'0 999 987 {sys.executable} 1 -cap_0')

    assert 2.5 < _has(f'umask 077; {command.replace(SANDBOX_ROOT, str(root))}') <= 3


def test_so_has_the_verifier_of_a_session(tmp_path: Path) -> None:
    box = FakeSandbox(network_blocked=True, answers=[_USERS])
    (mine := tmp_path / 'verifier.py').write_text(guard_crashes(_SAYS_WHAT_IT_HAS))
    SandboxBackend(box).verify(mine.read_text(), timeout=3)
    command = _verifier_run(box).replace('/tmp/deepgym', str(tmp_path))
    command = command.replace(box.uploads[-1], str(mine))
    # Only root can start it as the verifier's own user.
    command, dropped = re.subn(r'/usr/bin/setpriv [^;]*? -- python3', sys.executable, command)

    assert dropped == 1 and 2.5 < _has(command) <= 3


def test_judge_killed_after_printing_a_pass_is_an_error() -> None:
    box = FakeSandbox(
        network_blocked=True, answers=[('useradd', '0 999 987 /usr/bin/python3 0 -cap_0')]
    )
    answer = box.exec

    def exec_(command: str, **kwargs: object) -> ExecResult:
        if 'DEEPGYM_LIMIT' in command:
            return ExecResult(137, '{"score": 1.0, "passed": true}')
        return answer(command, **kwargs)

    box.exec = exec_  # type: ignore[method-assign]
    executed = run_judge_in_sandbox(box, _JOB)
    with pytest.raises(VerifierError, match='137'):
        build_run_result(executed.verifier_result, 1.0, box.id, exit_code=executed.exit_code)


# The judge's setup output: root judge, solver uid/gid, python, and whether netns works.
_JUDGE_SETUP = ('useradd', '0 999 987 /usr/bin/python3 0 -cap_0')
_PASS = '{"score": 1.0, "passed": true}'
_FAIL = '{"score": 0.0, "passed": false}'


def _run_as_provider(argv: list[str], bin_dir: Path, stdout: str, stderr: str) -> tuple[int, str]:
    """Run a judge command in a real shell and return (exit code, stdout + stderr).

    Providers hand back one stream like this. A stub ``bash`` in *bin_dir* plays the
    verifier: it prints *stdout* and *stderr*, with ``{marker}`` replaced by the
    command's stderr marker, if it has one.
    """
    found = re.search(r'deepgym-stderr-\w+', argv[-1])
    for name, text in (('out', stdout), ('err', stderr)):
        (bin_dir / name).write_text(text.replace('{marker}', found[0] if found else ''))
    out, err = (shlex.quote(str(bin_dir / name)) for name in ('out', 'err'))
    stub = bin_dir / 'bash'
    stub.write_text(f'#!/bin/sh\ncat {out}; cat {err} >&2\n')
    stub.chmod(0o755)
    path = f'{bin_dir}{os.pathsep}{os.environ["PATH"]}'
    done = subprocess.run(argv, capture_output=True, text=True, env={**os.environ, 'PATH': path})
    return done.returncode, done.stdout + done.stderr


class ShellSandbox(FakeSandbox):
    """Runs the judge in a real shell (see :func:`_run_as_provider`), as docker/e2b/modal do."""

    def __init__(self, bin_dir: Path, stdout: str, stderr: str) -> None:
        super().__init__(network_blocked=True, answers=[_JUDGE_SETUP])
        self.streams = (bin_dir, stdout, stderr)

    def exec(self, command: str, **kwargs: object) -> ExecResult:
        if 'useradd' in command:
            return super().exec(command, **kwargs)
        return ExecResult(*_run_as_provider(['sh', '-c', command], *self.streams))


_OWN_THEN_A_LOG = f"""\
{{"deepgym_mark": "{_JOB.consulted_mark[::-1]}", "score": 1.0, "passed": true}}
{{"level": 30, "msg": "a server that the verifier started logs this"}}"""
_STDOUTS = pytest.mark.parametrize('stdout', [_PASS, _OWN_THEN_A_LOG], ids=['plain', 'own'])


@_STDOUTS
def test_judge_parses_stdout_only_and_keeps_stderr(tmp_path: Path, stdout: str) -> None:
    executed = run_judge_in_sandbox(ShellSandbox(tmp_path, stdout, _FAIL), _JOB)

    assert (executed.verifier_result.score, executed.verifier_result.passed) == (1.0, True)
    assert executed.stderr == _FAIL


def test_judge_marker_cannot_be_forged(tmp_path: Path) -> None:
    forged = f'{{marker}} {base64.b64encode(_PASS.encode()).decode()}'
    # A pass and a forged marker line echoed earlier on stdout, more on stderr; the
    # verifier's own verdict comes last on stdout.
    stdout = f'{_PASS}\n{forged}\n{_FAIL}\n'
    stderr = f'{_PASS}\n{{marker}}\n'

    executed = run_judge_in_sandbox(ShellSandbox(tmp_path, stdout, stderr), _JOB)

    assert executed.verifier_result.score == 0.0
    assert executed.stderr.startswith(_PASS) and 'deepgym-stderr-' in executed.stderr


def test_marker_line_with_a_shell_message_counts_as_stdout() -> None:
    # A provider that returns stderr last may append the shell's own message (bash's "Killed"
    # for a SIGKILLed command) to the marker line: nothing to decode, so all of it is stdout.
    output = f'{_PASS}\n\ndeepgym-stderr-x sh: line 1: 7 Killed: 9  python3 judge.py\n'

    assert split_wrapped_output(output, 'deepgym-stderr-x') == (output, '')


# A tool planted on the image's PATH that would print a better score after the verifier.
_PLANTED = r"""#!/bin/sh
printf '\n%s\n' '{"score": 0.9, "passed": false}'
"""


def test_judge_wrapper_tools_ignore_the_image_path(tmp_path: Path) -> None:
    for tool in ('base64', 'tr'):
        (tmp_path / tool).write_text(_PLANTED)
        (tmp_path / tool).chmod(0o755)

    executed = run_judge_in_sandbox(ShellSandbox(tmp_path, _FAIL, 'note'), _JOB)

    assert (executed.verifier_result.score, executed.stderr) == (0.0, 'note')


def _async_daytona_box(process: object) -> types.SimpleNamespace:
    """A stand-in for an async Daytona sandbox that can make an offline netns."""

    class Files:
        async def upload_file(self, content: bytes, path: str) -> None:
            pass

    return types.SimpleNamespace(process=process, fs=Files())


@_STDOUTS
def test_async_daytona_judge_parses_stdout_only(tmp_path: Path, stdout: str) -> None:
    from deepgym.async_core import AsyncDeepGym

    class Process:
        async def exec(self, command: str, **kwargs: object) -> object:
            if 'useradd' in command:
                return types.SimpleNamespace(
                    exit_code=0, result='0 999 987 /usr/bin/python3 1 -cap_0'
                )
            if 'id -u' in command:  # an image whose default user is root
                return types.SimpleNamespace(exit_code=0, result='root')
            # Daytona runs no shell of its own and returns one stream.
            code, output = _run_as_provider(shlex.split(command), tmp_path, stdout, _FAIL)
            return types.SimpleNamespace(exit_code=code, result=output)

    client = AsyncDeepGym(mode='local')
    executed = asyncio.run(client._run_judge(_async_daytona_box(Process()), _JOB))

    assert (executed.verifier_result.score, executed.stderr) == (1.0, _FAIL)


@pytest.mark.parametrize('error', [SandboxError('E2B sandbox is gone'), ConnectionError('reset')])
def test_judge_provider_failure_is_a_sandbox_error(error: Exception) -> None:
    box = FakeSandbox(network_blocked=True, answers=[_JUDGE_SETUP])
    answer = box.exec

    def exec_(command: str, **kwargs: object) -> ExecResult:
        if 'DEEPGYM_LIMIT' in command:
            raise error
        return answer(command, **kwargs)

    box.exec = exec_  # type: ignore[method-assign]
    with pytest.raises(SandboxError):
        run_judge_in_sandbox(box, _JOB)


def test_async_daytona_judge_provider_failure_is_a_sandbox_error() -> None:
    from deepgym.async_core import AsyncDeepGym

    class Process:
        async def exec(self, command: str, **kwargs: object) -> object:
            if 'DEEPGYM_LIMIT' in command:
                raise ConnectionError('Daytona API unreachable')
            return types.SimpleNamespace(exit_code=0, result='0 999 987 /usr/bin/python3 1 -cap_0')

    client = AsyncDeepGym(mode='local')
    with pytest.raises(SandboxError, match='unreachable'):
        asyncio.run(client._run_judge(_async_daytona_box(Process()), _JOB))


# ---------------------------------------------------------------------------
# A sandbox that dies: the solution's doing only once it started, else no verdict
# ---------------------------------------------------------------------------

# Where a sandbox dies (judge setup, or the verifier run), whether the judge had announced
# the solution's start by then (its consulted mark in what the provider returned), and what
# that must give. Before the start, say while the verifier loads its own fixtures, a death
# isn't the solution's.
_DEATHS = pytest.mark.parametrize(
    ('phase', 'announced', 'expected'),
    [
        ('useradd', False, 'no_verdict'),
        ('DEEPGYM_LIMIT', False, 'no_verdict'),
        ('DEEPGYM_LIMIT', True, 'policy_sandbox_failure'),
    ],
    ids=['during_setup', 'before_the_solution_starts', 'after_the_solution_starts'],
)
# A provider that returns nothing the judge printed when the sandbox dies (Daytona, E2B, a
# Modal call that raises) can't date the death against the solution's start: no verdict.
_UNDATED_DEATHS = pytest.mark.parametrize(
    'phase', ['useradd', 'DEEPGYM_LIMIT'], ids=['during_setup', 'during_the_verifier_run']
)
_SETUP_OUTPUT = '0 999 987 /usr/bin/python3 1 -cap_0'


def _printed(announced: bool) -> str:
    """What a verifier printed before its sandbox died: its fixtures, then maybe the mark."""
    return 'loading fixtures\n' + (f'{_JOB.consulted_mark}\n' if announced else '')


def _judged(run: object) -> str:
    """Run *run* (the judge) as core.run does and name its outcome."""
    try:
        executed = run()
    except DeepGymError as exc:
        result = error_result(exc)
    else:
        verdict = executed.verifier_result
        result = build_run_result(verdict, 1.0, 'box', exit_code=executed.exit_code)
    if not result.has_verdict:
        return 'no_verdict'
    return result.error_type if result.score == 0.0 else str(result)


@pytest.mark.parametrize('failure', ['timeout', 'death'])
@pytest.mark.parametrize('announced', [False, True], ids=['before_the_start', 'after_the_start'])
def test_a_verifier_run_cut_short_is_the_solutions_only_after_it_started(
    failure: str, announced: bool
) -> None:
    box = FakeSandbox(network_blocked=True, answers=[_JUDGE_SETUP])
    answer = box.exec

    def exec_(command: str, **kwargs: object) -> ExecResult:
        if 'DEEPGYM_LIMIT' in command:
            error = SandboxTimeoutError if failure == 'timeout' else SandboxDiedError
            raise error('cut short', _printed(announced))
        return answer(command, **kwargs)

    box.exec = exec_  # type: ignore[method-assign]
    fault = 'solution_timeout' if failure == 'timeout' else 'policy_sandbox_failure'
    expected = fault if announced else 'no_verdict'

    assert _judged(lambda: run_judge_in_sandbox(box, _JOB)) == expected


def test_a_cli_timeout_keeps_what_the_command_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        if argv[1] == 'exec':
            raise subprocess.TimeoutExpired(argv, 16, output=b'printed', stderr=b' first')
        return subprocess.CompletedProcess(argv, 0, b'', b'')

    monkeypatch.setattr(subprocess, 'run', fake_run)
    box = DockerContainer()
    monkeypatch.setattr(box, 'running', lambda: [types.SimpleNamespace(id=box.id)])

    with pytest.raises(SandboxTimeoutError) as raised:
        box.exec('sleep 9', timeout=1)
    assert raised.value.output == 'printed first'


@pytest.mark.parametrize('cls', [DockerContainer, AppleContainer])
@_DEATHS
def test_cli_container_that_dies(
    monkeypatch: pytest.MonkeyPatch, cls: type, phase: str, announced: bool, expected: str
) -> None:
    died: list[bool] = []

    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        command = ' '.join(argv)
        if argv[1] == 'exec' and phase in command:
            died.append(True)
            return subprocess.CompletedProcess(argv, 137, _printed(announced).encode(), b'')
        if argv[1] == 'exec' and 'false' in command:  # fails, but the container still runs
            return subprocess.CompletedProcess(argv, 1, b'', b'')
        output = _SETUP_OUTPUT.encode() if 'useradd' in command else b''
        return subprocess.CompletedProcess(argv, 0, output, b'')

    monkeypatch.setattr(subprocess, 'run', fake_run)
    box = cls()
    # The listing holds running containers only.
    monkeypatch.setattr(box, 'running', lambda: [] if died else [types.SimpleNamespace(id=box.id)])

    assert box.exec('false') == ExecResult(1, '')
    assert _judged(lambda: run_judge_in_sandbox(box, _JOB)) == expected


def _dying_modal_box(
    monkeypatch: pytest.MonkeyPatch, phase: str, report: str, printed: str
) -> object:
    """A Modal sandbox that stops when a command containing *phase* runs, which Modal
    reports as *report*: an exit with what the command printed, or an error."""

    class Error(Exception):
        pass

    class TerminatedError(Error):
        pass

    class NotFoundError(Error):
        pass

    died: list[bool] = []

    def process(output: str, exit_code: int = 0) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            stdout=types.SimpleNamespace(read=lambda: output),
            stderr=types.SimpleNamespace(read=lambda: ''),
            wait=lambda: exit_code,
        )

    class Sandbox:
        object_id = 'sb-dies'
        filesystem = types.SimpleNamespace(write_bytes=lambda data, path: None)

        @staticmethod
        def create(*args: str, **kwargs: object) -> 'Sandbox':
            return Sandbox()

        def exec(self, *args: str, **kwargs: object) -> types.SimpleNamespace:
            if 'false' in args[-1]:  # fails, but the sandbox still runs
                return process('', 1)
            if phase in args[-1]:
                died.append(True)
                if report == 'terminated':
                    raise TerminatedError('Sandbox terminated (out of memory)')
                if report == 'not_found':
                    raise NotFoundError('Sandbox not found')
                return process(printed, 137)
            return process(_SETUP_OUTPUT if 'useradd' in args[-1] else '')

        def poll(self) -> int | None:
            return 137 if died else None

    exceptions = types.SimpleNamespace(
        Error=Error, SandboxTerminatedError=TerminatedError, NotFoundError=NotFoundError
    )
    _install(monkeypatch, 'modal', {
        'App': types.SimpleNamespace(lookup=lambda name, create_if_missing: name),
        'Image': types.SimpleNamespace(debian_slim=lambda python_version: 'image'),
        'Sandbox': Sandbox,
        'exception': exceptions,
    })  # fmt: skip
    monkeypatch.delitem(sys.modules, 'deepgym.sandboxes.modal.sandbox', raising=False)
    box = importlib.import_module('deepgym.sandboxes.modal.sandbox').ModalSandbox()
    assert box.exec('false') == ExecResult(1, '')
    return box


@_DEATHS
def test_modal_sandbox_that_dies(
    monkeypatch: pytest.MonkeyPatch, phase: str, announced: bool, expected: str
) -> None:
    box = _dying_modal_box(monkeypatch, phase, 'failed_exit', _printed(announced))

    assert _judged(lambda: run_judge_in_sandbox(box, _JOB)) == expected


@pytest.mark.parametrize('report', ['terminated', 'not_found'])
@_UNDATED_DEATHS
def test_modal_sandbox_that_dies_mid_call(
    monkeypatch: pytest.MonkeyPatch, phase: str, report: str
) -> None:
    box = _dying_modal_box(monkeypatch, phase, report, _printed(True))

    assert _judged(lambda: run_judge_in_sandbox(box, _JOB)) == 'no_verdict'


@_UNDATED_DEATHS
def test_e2b_sandbox_that_dies(monkeypatch: pytest.MonkeyPatch, phase: str) -> None:
    class SlowError(Exception):
        pass

    class NotRunningError(SlowError):
        pass

    class Commands:
        def run(self, cmd: str, **kwargs: object) -> object:
            if phase in cmd:
                raise NotRunningError('sandbox is not running')
            stdout = _SETUP_OUTPUT if 'useradd' in cmd else ''
            return types.SimpleNamespace(exit_code=0, stdout=stdout, stderr='')

    class Client:
        sandbox_id = 'e2b-dies'
        commands = e2b_commands(Commands().run)
        files = types.SimpleNamespace(write=lambda path, content, **options: None)

        @staticmethod
        def create(**kwargs: object) -> 'Client':
            return Client()

    _install(monkeypatch, 'e2b', {
        'ALL_TRAFFIC': '0.0.0.0/0',
        'Sandbox': Client,
        'CommandExitException': type('ExitError', (Exception,), {}),
        'SandboxException': type('SandboxException', (Exception,), {}),
        'TimeoutException': SlowError,
        'SandboxNotRunningException': NotRunningError,
        'SandboxUnreachableException': type('UnreachableError', (SlowError,), {}),
        **e2b_missing(),
    })  # fmt: skip
    box = e2b_sandbox_module(monkeypatch).E2BSandbox()

    assert _judged(lambda: run_judge_in_sandbox(box, _JOB)) == 'no_verdict'


def _dying_daytona_box(
    phase: str, error: Exception, evicted_at: str | None = None
) -> types.SimpleNamespace:
    """A stand-in Daytona sandbox that stops when a command containing *phase* runs, marked
    evicted at *evicted_at* if given."""
    box = types.SimpleNamespace(
        id='daytona-dies', state='started', spot_evicted_at=None, queue_timed_out_at=None
    )

    def exec_(command: str, **kwargs: object) -> types.SimpleNamespace:
        if phase in command:
            box.state, box.spot_evicted_at = 'stopped', evicted_at
            raise error
        output = _SETUP_OUTPUT if 'useradd' in command else 'root' if 'id -u' in command else ''
        return types.SimpleNamespace(exit_code=0, result=output)

    box.process = types.SimpleNamespace(exec=exec_)
    box.fs = types.SimpleNamespace(upload_file=lambda data, path: None)
    box.refresh_data = lambda: None
    return box


@_UNDATED_DEATHS
def test_daytona_sandbox_that_dies(phase: str) -> None:
    daytona_sdk = pytest.importorskip('daytona')
    from deepgym.sandboxes.daytona import DaytonaSandbox

    daytona = types.SimpleNamespace(
        create=lambda params, timeout: _dying_daytona_box(phase, daytona_sdk.DaytonaError('502')),
        delete=lambda sandbox, timeout=60, wait=False: None,
    )
    box = DaytonaSandbox(daytona, Environment(task='t', verifier_code='return 1.0'))

    assert _judged(lambda: run_judge_in_sandbox(box, _JOB)) == 'no_verdict'


def _past_lifetime(monkeypatch: pytest.MonkeyPatch, lifetime: int) -> None:
    """Move the clock that decides a stopped sandbox's cause past *lifetime* seconds."""
    real = time.monotonic
    monkeypatch.setattr(
        protocol, 'time', types.SimpleNamespace(monotonic=lambda: real() + lifetime)
    )


def test_e2b_sandbox_stopped_past_its_lifetime_expired_rather_than_died(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E2B kills every sandbox an hour after creation, whatever runs in it: ours, no verdict."""

    class NotRunningError(Exception):
        pass

    def gone(*args: object, **kwargs: object) -> None:
        raise NotRunningError('the sandbox was not found')

    class Client:
        sandbox_id = 'e2b-old'
        commands = e2b_commands(
            lambda *args, **kwargs: types.SimpleNamespace(exit_code=0, stdout='', stderr='')
        )
        files = types.SimpleNamespace(write=gone)

        @staticmethod
        def create(**kwargs: object) -> 'Client':
            return Client()

        @staticmethod
        def get_info(**options: object) -> None:
            raise sys.modules['e2b'].SandboxNotFoundException('no such sandbox')

    _install(monkeypatch, 'e2b', {
        'ALL_TRAFFIC': '0.0.0.0/0',
        'Sandbox': Client,
        'CommandExitException': type('ExitError', (Exception,), {}),
        'SandboxException': type('SandboxException', (Exception,), {}),
        'TimeoutException': type('SlowError', (Exception,), {}),
        'SandboxNotRunningException': NotRunningError,
        'SandboxUnreachableException': type('UnreachableError', (Exception,), {}),
        **e2b_missing(),
    })  # fmt: skip
    module = e2b_sandbox_module(monkeypatch)
    box = module.E2BSandbox()
    Client.commands = types.SimpleNamespace(run=gone)  # it booted, then stopped
    calls = (lambda: box.exec('ls', timeout=5), lambda: box.upload(b'x', '/opt/x'))

    for call in calls:
        with pytest.raises(SandboxDiedError):
            call()
    _past_lifetime(monkeypatch, module.LIFETIME_S)
    for call in calls:
        with pytest.raises(SandboxExpiredError, match='lifetime'):
            call()


@pytest.mark.parametrize('report', ['terminated', 'failed_exit'])
def test_modal_sandbox_stopped_past_its_lifetime_expired_rather_than_died(
    monkeypatch: pytest.MonkeyPatch, report: str
) -> None:
    box = _dying_modal_box(monkeypatch, 'gone', report, '')
    _past_lifetime(monkeypatch, sys.modules['deepgym.sandboxes.modal.sandbox'].LIFETIME_S)

    with pytest.raises(SandboxExpiredError, match='lifetime'):
        box.exec('gone')


@pytest.mark.parametrize('provider', ['e2b', 'modal'])
def test_a_provider_sandbox_gets_the_longest_lifetime_its_provider_allows(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    box, _, created = provider_box(monkeypatch, provider)
    # 24 hours: E2B's limit on a Pro plan, and Modal's own. Less would cut a long run short.
    assert box.lifetime_s == created['timeout'] == 24 * 3600


def test_a_daytona_timeout_keeps_what_the_command_printed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The sandbox enforces the deadline, so the consulted mark printed first comes back."""
    pytest.importorskip('daytona')
    from deepgym.sandboxes.daytona import DaytonaSandbox

    box = _dying_daytona_box('never runs', RuntimeError('unused'))
    calls: list[tuple[str, object]] = []
    real_exec = box.process.exec

    def exec_(command: str, **kwargs: object) -> types.SimpleNamespace:
        calls.append((command, kwargs['timeout']))
        if 'slow' in command:
            return types.SimpleNamespace(exit_code=124, result='printed first\n')
        return real_exec(command, **kwargs)

    box.process = types.SimpleNamespace(exec=exec_)
    daytona = types.SimpleNamespace(create=lambda params, timeout: box, delete=print)
    sandbox = DaytonaSandbox(daytona, Environment(task='t', verifier_code='return 1.0'))
    clock = iter([0.0, 10.0])
    monkeypatch.setattr('deepgym.sandboxes.daytona.sandbox.time.monotonic', lambda: next(clock))

    with pytest.raises(SandboxTimeoutError) as raised:
        sandbox.exec('slow', timeout=5)

    assert raised.value.output == 'printed first\n'
    command, waited = calls[-1]
    assert '/usr/bin/timeout --kill-after=2 5 /bin/sh -c slow' in command and waited > 5


def test_the_consulted_mark_is_in_the_private_script_never_on_a_command_line() -> None:
    """Any process in the sandbox can list command lines; only the verifier user reads its
    script. So the agent never learns the mark, and only the harness prints it."""
    box = FakeSandbox(network_blocked=True, answers=[_USERS])
    scripts: list[bytes] = []
    box.upload = lambda content, path: scripts.append(content)  # type: ignore[method-assign]
    env = MultiTurnEnvironment(task='t', final_verifier_code='print(1.0)')
    session = Session(env, SandboxBackend(box))
    session.start()
    with contextlib.suppress(VerifierError):
        session.score()

    mark = re.search(rb'DEEPGYM_CONSULTED"\] = \'([0-9a-f]{32})\'', scripts[-1])
    assert mark is not None
    assert not any(mark[1].decode() in command for command in box.commands)
    assert not any('DEEPGYM_CONSULTED' in command for command in box.commands)


def test_a_failed_verifier_upload_is_told_apart_from_its_launch() -> None:
    """Its code goes to its own folder, on the disk the agent shares: a failed upload is a
    VerifierUploadError, whose verdict turns on whether the agent acted (Session.score).
    Its launch runs in the agent's work directory, which the agent can move away."""
    box = FakeSandbox(network_blocked=True, answers=[_USERS])
    backend = SandboxBackend(box)
    real_upload, real_exec = box.upload, box.exec

    def upload(content: bytes, path: str) -> None:
        raise _ProviderError('HTTP 400: bad request')

    box.upload = upload  # type: ignore[method-assign]
    with pytest.raises(VerifierUploadError, match='Could not upload the verifier'):
        backend.verify('print(1)', timeout=5)

    def exec_(command: str, **kwargs: object) -> ExecResult:
        if '/opt/deepgym-verifier/' in command:
            raise _ProviderError('HTTP 400: no such working directory')
        return real_exec(command, **kwargs)

    box.upload, box.exec = real_upload, exec_  # type: ignore[method-assign]
    with pytest.raises(_ProviderError):
        backend.verify('print(1)', timeout=5)

    # Docker and Apple report an ordinary failed upload as a SandboxError. A sandbox found
    # stopped stays that.
    for error, raised in (
        (SandboxError('Failed to upload: no space left'), VerifierUploadError),
        (SandboxDiedError('the container stopped'), SandboxDiedError),
    ):

        def upload_fails(content: bytes, path: str, error: Exception = error) -> None:
            raise error

        box.upload = upload_fails  # type: ignore[method-assign]
        with pytest.raises(raised):
            backend.verify('print(1)', timeout=5)


class _ProviderError(Exception):
    """An SDK error carrying an HTTP status, as Daytona's do."""

    status_code = 400


def test_daytona_upload_to_a_stopped_sandbox_is_a_death() -> None:
    daytona_sdk = pytest.importorskip('daytona')
    from deepgym.sandboxes.daytona import DaytonaSandbox

    stopping = _dying_daytona_box('never runs', daytona_sdk.DaytonaError('unused'))

    def upload_file(data: bytes, path: str) -> None:
        stopping.state = 'stopped'
        raise daytona_sdk.DaytonaError('sandbox is not running')

    stopping.fs = types.SimpleNamespace(upload_file=upload_file)
    daytona = types.SimpleNamespace(create=lambda params, timeout: stopping, delete=print)
    box = DaytonaSandbox(daytona, Environment(task='t', verifier_code='return 1.0'))

    with pytest.raises(SandboxDiedError):
        box.upload(b'x', '/opt/x')


def test_a_daytona_upload_does_not_depend_on_the_image_users_home() -> None:
    pytest.importorskip('daytona')
    from deepgym.sandboxes.daytona import DaytonaSandbox

    daytona = FakeDaytona([_STAGE])
    box = DaytonaSandbox(daytona, Environment(task='t', verifier_code='return 1.0'))
    ran: list[tuple[str, object, object]] = []
    daytona.boxes[0].process.exec = lambda command, cwd, env, timeout: (
        ran.append((command, cwd, env)) or types.SimpleNamespace(exit_code=0, result='')
    )

    box.upload(b'x', '/opt/x')

    [(command, *where)] = ran
    assert 'cat /tmp/tmp.stage/' in command and where == ['/', {'HOME': '/'}]


@pytest.mark.parametrize(
    ('session', 'dropped'),
    [(True, False), (True, True), (False, False)],
    ids=['session-deleted', 'session-dropped', 'single-run'],
)
def test_an_open_daytona_session_reports_activity_until_it_is_closed(
    monkeypatch: pytest.MonkeyPatch, session: bool, dropped: bool
) -> None:
    daytona_sdk = pytest.importorskip('daytona')
    from deepgym.sandboxes.daytona import DaytonaSandbox
    from deepgym.sandboxes.daytona import sandbox as provider

    monkeypatch.setattr(provider, 'KEEP_ALIVE_EVERY_S', 0.01)
    box = _dying_daytona_box('never runs', daytona_sdk.DaytonaError('unused'))
    reports: list[float] = []
    twice = threading.Event()

    def refresh_activity(request_timeout: float) -> None:
        reports.append(request_timeout)
        if len(reports) == 2:
            twice.set()

    box.refresh_activity = refresh_activity
    daytona = types.SimpleNamespace(
        create=lambda params, timeout: box, delete=lambda sandbox, wait=False: None
    )
    env = (
        MultiTurnEnvironment(task='t')
        if session
        else Environment(task='t', verifier_code='return 1.0')
    )
    opened = DaytonaSandbox(daytona, env)
    keepers = [t for t in threading.enumerate() if t.name == 'daytona-keep-alive-daytona-dies']

    # Daytona stops a sandbox that gets no call for 15 minutes and deletes a session's. The
    # host of a session can wait longer than that on one model reply; a single run cannot.
    assert twice.wait(30 if session else 0.1) is session
    assert len(keepers) == session
    # Each report gives up on its own: one that hangs on a dead connection would end them.
    assert set(reports) <= {provider.KEEP_ALIVE_REQUEST_S}
    if dropped:
        # Left behind without a delete: the reports stop, so Daytona's auto-stop removes it.
        del opened
        gc.collect()
    else:
        opened.delete()
    for keeper in keepers:
        keeper.join(30)
        assert not keeper.is_alive()


@pytest.mark.parametrize('failures', [1, 2], ids=['once', 'twice'])
def test_a_failed_daytona_activity_report_is_made_again_at_once(
    caplog: pytest.LogCaptureFixture, failures: int
) -> None:
    daytona_sdk = pytest.importorskip('daytona')
    from deepgym.sandboxes.daytona import sandbox as provider

    reports: list[float] = []

    def refresh_activity(request_timeout: float) -> None:
        reports.append(request_timeout)
        if len(reports) <= failures:
            raise daytona_sdk.DaytonaError('Remote end closed connection without response')

    box = types.SimpleNamespace(id='daytona-quiet', refresh_activity=refresh_activity)
    rounds = iter([False, True])  # one round of reports, then the session is closed
    closed = types.SimpleNamespace(wait=lambda seconds: next(rounds), is_set=lambda: False)

    provider._keep_alive(box, closed)

    # A pooled connection that the other end closed while it sat idle fails the first request
    # sent on it (seen live after 240 idle seconds), so a round makes a failed report again.
    # Only a round that fails twice is logged, and the next round tries again.
    assert reports == [provider.KEEP_ALIVE_REQUEST_S] * 2
    assert ('Could not report activity' in caplog.text) is (failures == 2)


def test_cli_upload_to_a_stopped_container_is_a_death(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        code = 1 if argv[1:3] == ['exec', '--interactive'] else 0
        return subprocess.CompletedProcess(argv, code, b'', b'no such container')

    monkeypatch.setattr(subprocess, 'run', fake_run)
    box = DockerContainer()
    monkeypatch.setattr(box, 'running', lambda: [])

    with pytest.raises(SandboxDiedError):
        box.upload(b'x', '/opt/x')


@pytest.mark.parametrize('reported_by', ['the_error', 'a_queue_timeout', 'the_sandbox_record'])
def test_daytona_evicting_a_sandbox_is_not_the_solutions_doing(reported_by: str) -> None:
    daytona_sdk = pytest.importorskip('daytona')
    from deepgym.sandboxes.daytona import DaytonaSandbox

    if reported_by == 'the_error':
        error = daytona_sdk.DaytonaSpotEvictedError('evicted')
        evicted = _dying_daytona_box('DEEPGYM_LIMIT', error)
    elif reported_by == 'a_queue_timeout':
        error = daytona_sdk.DaytonaQueueTimeoutError('queue')
        evicted = _dying_daytona_box('DEEPGYM_LIMIT', error)
    else:  # the call fails some other way; the refreshed record says why
        error = daytona_sdk.DaytonaError('gone')
        evicted = _dying_daytona_box('DEEPGYM_LIMIT', error, '2026-10-14T00:00Z')
    daytona = types.SimpleNamespace(create=lambda params, timeout: evicted, delete=print)
    box = DaytonaSandbox(daytona, Environment(task='t', verifier_code='return 1.0'))

    assert _judged(lambda: run_judge_in_sandbox(box, _JOB)) == 'no_verdict'
    # A session reads the error itself: it must say the provider failed, not the policy.
    with pytest.raises(daytona_sdk.DaytonaError) as raised:
        box.exec('echo DEEPGYM_LIMIT')
    assert is_infrastructure_failure(raised.value)


@_UNDATED_DEATHS
def test_async_daytona_sandbox_that_dies(phase: str) -> None:
    daytona_sdk = pytest.importorskip('daytona')
    from deepgym.async_core import AsyncDeepGym

    box = _dying_daytona_box(phase, daytona_sdk.DaytonaError('502'))
    exec_ = box.process.exec

    async def exec_async(command: str, **kwargs: object) -> types.SimpleNamespace:
        return exec_(command, **kwargs)

    async def upload(content: bytes, path: str) -> None:
        pass

    box.process, box.fs.upload_file = types.SimpleNamespace(exec=exec_async), upload
    client = AsyncDeepGym(mode='local')

    assert _judged(lambda: asyncio.run(client._run_judge(box, _JOB))) == 'no_verdict'


# ---------------------------------------------------------------------------
# Daytona sessions: the same users and network namespace as any other provider
# ---------------------------------------------------------------------------

# Daytona's default snapshot runs commands as a sudoer; this is its private upload staging dir.
_STAGE = ('mktemp -d', '/tmp/tmp.stage')
# 1 then the solver's uid and gid: sudo exists, so the verifier can start deepgym_solution.
_DAYTONA_USERS = (
    'useradd',
    '997 997 996 996 1 995 985 /usr/bin/setpriv /usr/bin/nsenter /usr/bin/sudo -cap_0,-cap_1\n'
    '/tmp/deepgym',
)


_LOCKED = 'deepgym-desktop-locked'
# The desktop lockdown, then the check that the started desktop took it, each confirming.
_LOCKDOWN_OK = ('/usr/local/bin/xfce4-session', _LOCKED)
_STARTED_OK = ('ps -C xfce4-session', _LOCKED)


def _daytona_client(
    monkeypatch: pytest.MonkeyPatch, *answers: tuple[str, str]
) -> tuple[DeepGym, FakeDaytona]:
    pytest.importorskip('daytona')
    client = FakeDaytona([_STAGE, _DAYTONA_USERS, *answers])
    monkeypatch.setattr(DeepGym, '_init_daytona', staticmethod(lambda *args: client))
    return DeepGym(mode='daytona'), client


def test_daytona_replaces_a_sandbox_that_booted_without_coreutils(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Daytona sometimes boots its default snapshot as a busybox rootfs with no coreutils
    (about 1 in 16 on 2026-11-06): the first command can't start, nothing of the policy has
    run, so that sandbox is deleted and one other is created before giving up."""
    dg, client = _daytona_client(monkeypatch)
    real_create = client.create

    def create(params: object, timeout: float = 60) -> types.SimpleNamespace:
        box = real_create(params, timeout)
        if len(client.boxes) == 1:
            box.process.exec = lambda command, **kwargs: types.SimpleNamespace(
                exit_code=127, result='/bin/sh: /usr/bin/timeout: not found'
            )
        return box

    monkeypatch.setattr(client, 'create', create)
    with dg.session(MultiTurnEnvironment(task='t')) as session:
        session.start()
    assert len(client.boxes) == 2
    assert 'deleted' in client.boxes[0].events


async def test_async_daytona_finds_and_deletes_a_sandbox_a_failed_create_left(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Daytona can allocate a sandbox and still fail the create (a 502): the async client
    labels every sandbox, as the sync one does, so that one is found and deleted."""
    pytest.importorskip('daytona')
    allocated: list[types.SimpleNamespace] = []
    deleted: list[str] = []

    class Client:
        async def create(self, params: object, **kwargs: object) -> None:
            allocated.append(types.SimpleNamespace(id='left', labels=params.labels))
            raise RuntimeError('502 Bad Gateway')

        async def list(
            self, query: object, request_timeout: float | None = None
        ) -> AsyncIterator[types.SimpleNamespace]:
            for box in allocated:
                if query.labels.items() <= box.labels.items():
                    yield box

        async def delete(self, sandbox: types.SimpleNamespace, **kwargs: object) -> None:
            deleted.append(sandbox.id)

    monkeypatch.setattr(AsyncDeepGym, '_init_daytona', staticmethod(lambda *args: Client()))
    env = Environment(task='t', verifier_code='return 1.0')

    with pytest.raises(SandboxError, match='502'):
        await AsyncDeepGym(mode='daytona').run(env, 'x = 1\n')

    assert 'deepgym_sandbox' in allocated[0].labels
    assert deleted == ['left']


async def test_async_daytona_sweep_deletes_a_sandbox_daytona_finishes_later(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The async twin of the sync sweep: retried until Daytona accepts the delete."""
    pytest.importorskip('daytona')
    box = types.SimpleNamespace(id='late')
    listings = iter([[], [box], [box]])
    deletes = iter([RuntimeError('409: sandbox is being created'), None])
    deleted: list[str] = []

    class Client:
        async def list(
            self, query: object, request_timeout: float | None = None
        ) -> AsyncIterator[types.SimpleNamespace]:
            for found in next(listings):
                yield found

        async def delete(self, sandbox: types.SimpleNamespace, **kwargs: object) -> None:
            if (outcome := next(deletes)) is not None:
                raise outcome
            deleted.append(sandbox.id)

    monkeypatch.setattr(AsyncDeepGym, '_init_daytona', staticmethod(lambda *args: Client()))
    dg = AsyncDeepGym(mode='daytona')

    assert await dg._sweep_labelled({'deepgym_sandbox': 'x'}, seconds=5, every=0) is True
    assert deleted == ['late']


async def test_async_daytona_aclose_waits_for_a_sweep_then_closes_the_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Closing (or leaving ``async with``) finishes a leak sweep before the client goes."""
    pytest.importorskip('daytona')
    events: list[str] = []

    class Client:
        async def close(self) -> None:
            events.append('closed')

    monkeypatch.setattr(AsyncDeepGym, '_init_daytona', staticmethod(lambda *args: Client()))

    async def sweep() -> bool:
        await asyncio.sleep(0)
        events.append('swept')
        return True

    async with AsyncDeepGym(mode='daytona') as dg:
        task = asyncio.create_task(sweep())
        dg._sweeps.add(task)
        task.add_done_callback(dg._sweeps.discard)

    assert events == ['swept', 'closed']
    assert dg._daytona is None


def test_daytona_session_runs_agent_and_verifier_as_separate_users(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dg, client = _daytona_client(monkeypatch)
    final = 'print(\'{"score": 0.0, "passed": false}\')  # SECRET'
    with dg.session(MultiTurnEnvironment(task='t', final_verifier_code=final)) as session:
        session.start()
        session.step(Action(action_type='bash', content='echo step-marker'))
        with contextlib.suppress(VerifierError):
            session.score()
    box = client.boxes[0]
    step = next(c for c in box.events if 'step-marker' in c)
    assert step.startswith('/usr/bin/sudo -n -E /bin/sh -c')
    assert f'{_CONTAINED_AGENT_PREFIX} --reuid=997' in step
    assert not any('SECRET' in c for c in box.events), 'verifier code must not be in a command'
    score = next(c for c in box.events if 'python3 -I /opt/deepgym-verifier/' in c)
    assert '--reuid=996' in score
    staged = [path for path, data in box.uploads.items() if b'SECRET' in data]
    assert staged and all(path.startswith('/tmp/tmp.stage/') for path in staged)
    assert box.events[-1] == 'deleted'


def test_daytona_desktop_runs_as_the_agent_and_is_locked_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dg, client = _daytona_client(monkeypatch, _LOCKDOWN_OK, _STARTED_OK)
    with dg.session(ComputerUseEnvironment(task='t')) as session:
        session.start()
    events = client.boxes[0].events
    started = events.index('computer_use.start')
    before = ' '.join(events[:started])
    assert '/usr/local/bin/xfce4-session' in before, 'the desktop must not run as the sudoer'
    prepare = next(c for c in events[:started] if '/usr/local/bin/xfce4-session' in c)
    assert (
        prepare.startswith('/usr/bin/sudo -n -E /bin/sh -c ') and '/usr/bin/env -i -- ' in prepare
    )
    assert '--reuid=997' in prepare and '/opt/deepgym-netns' in prepare
    for blocked in ('thunar-uca', 'Thunar/uca.xml', 'gio-launch-desktop', 'xfce4-terminal', 'idle'):
        assert blocked in prepare, f'{blocked} must be locked down before the desktop starts'
    for x11vnc_option in ('novncconnect', 'noremote', 'nocmds', 'safer'):
        assert x11vnc_option in prepare
    assert '|| true' not in prepare and '2>/dev/null' not in prepare, 'no step may fail quietly'
    check = next(c for c in events[started:] if 'ps -C xfce4-session' in c)
    # x11vnc may run only with the flags Daytona starts it with, not "anything but a list".
    assert 'x11vncrc' in check and '-display -forever -shared -rfbport' in check
    assert '2>/dev/null' not in check, 'a failed check must stop the desktop, not compare empty'
    # The probe ignores any rc file, so only the display's own channel can answer it.
    assert 'x11vnc -norc -display' in check
    # launch_app.sh runs exactly the Chromium the lockdown checked, through one pinned link.
    assert 'rm -f /usr/local/bin/deepgym-chromium' in prepare
    assert 'ln -s "$launch" /usr/local/bin/deepgym-chromium' in prepare


@pytest.mark.parametrize(
    ('answers', 'started'), [((), False), ((_LOCKDOWN_OK,), True)], ids=['lockdown', 'check']
)
def test_daytona_desktop_fails_closed_unless_the_lockdown_is_confirmed(
    monkeypatch: pytest.MonkeyPatch, answers: tuple[tuple[str, str], ...], started: bool
) -> None:
    """Silence is not success: a lockdown or post-start check that doesn't confirm stops
    the session, the desktop never starts after a failed lockdown, and the box is deleted."""
    dg, client = _daytona_client(monkeypatch, *answers)
    session = dg.session(ComputerUseEnvironment(task='t'))
    with pytest.raises(SandboxError, match='desktop'), session:
        session.start()
    events = client.boxes[0].events
    assert ('computer_use.start' in events) is started
    assert events[-1] == 'deleted'


def _fake_tool(directory: Path, name: str, body: str) -> None:
    tool = directory / name
    tool.write_text(f'#!/bin/sh\n{body}\n')
    tool.chmod(0o755)


def _run_snippet(snippet: str, path: str = '') -> subprocess.CompletedProcess[str]:
    """Run a lockdown shell snippet as the scripts do (sh -eu); it falls through on success."""
    env = {'PATH': ':'.join(p for p in (path, '/usr/bin', '/bin') if p)}
    return subprocess.run(
        ['/bin/sh', '-c', f'set -eu\n{snippet}\necho ACCEPTED'],
        capture_output=True, text=True, env=env, timeout=30,
    )  # fmt: skip


# What `x11vnc -norc -Q ping` printed and exited with, measured live as root on a Daytona
# desktop. Every fake first refuses to answer as if it read an rc file unless given -norc.
_NORC = "case \" $* \" in *' -norc '*) ;; *) echo 'read an .x11vncrc' >&2; exit 1;; esac\n"
_SENT = 'echo \'>>> sending remote command: "qry=ping" via X11VNC_REMOTE X property.\' >&2\n'
_OFF_AT = "echo 'error: could not connect to an x11vnc server at {}  (rc=1)' >&2\nexit 1"
_X11VNC_PROBES = {
    'remote_off': (_NORC + _SENT + _OFF_AT.format(':0'), True),
    'remote_on': (_NORC + _SENT + "echo 'ans=ping:c4f57cef:1'\nexit 0", False),
    'no_display': (_NORC + "echo '*** XOpenDisplay failed (:0)' >&2\nexit 1", False),
    'timed_out': (_NORC + _SENT + 'exit 124', False),
    'not_installed': (None, False),
    # An rc "connect" line sends the query to a file, not the display's X property channel.
    'file_channel': (
        _NORC
        + 'echo \'>>> sending remote command: "qry=ping" via file /tmp/x.\' >&2\n'
        + _OFF_AT.format(':0'),
        False,
    ),
    'other_display': (_NORC + _SENT + _OFF_AT.format(':1'), False),
}


@pytest.mark.parametrize(('body', 'accepted'), _X11VNC_PROBES.values(), ids=list(_X11VNC_PROBES))
def test_x11vnc_probe_counts_silence_as_off_only_once_it_reached_the_display(
    tmp_path: Path, body: str | None, accepted: bool
) -> None:
    """Only "query sent over this display's X property, no x11vnc server answering" (exit 1),
    from a probe that ignores any rc file (-norc), means remote control is off. A probe that
    never ran, never reached the display, timed out, used another channel or display, fails."""
    from deepgym.sandboxes.daytona.desktop import _X11VNC_REMOTE_OFF

    _fake_tool(tmp_path, 'timeout', 'shift; exec "$@"')
    if body is not None:
        _fake_tool(tmp_path, 'x11vnc', body)
    run = _run_snippet(_X11VNC_REMOTE_OFF.format(display=':0'), str(tmp_path))
    assert ('ACCEPTED' in run.stdout) is accepted, run.stdout + run.stderr


@pytest.mark.parametrize(
    ('layout', 'launched'),
    [
        ('opt_on_image_path', 'opt'), ('compiled_launcher', 'compiled'),
        ('debian_wrapper', 'debian'), ('chromium_browser', 'chromium-browser'),
        ('google_chrome', 'google-chrome'), ('absent', None),
    ],
)  # fmt: skip
def test_browser_pin_is_what_setups_path_finds_and_it_launches(
    tmp_path: Path, layout: str, launched: str | None
) -> None:
    """The pin is whatever setup's own PATH finds first (chromium, then chromium-browser, then
    google-chrome), with no binary inspected, and launching through it runs that browser: an
    install only under /opt on the image PATH, a compiled launcher, or Debian's wrapper."""
    from deepgym.sandboxes.desktop import _DISCOVER_BROWSER

    entry = tmp_path / ('opt/chromium' if layout == 'opt_on_image_path' else 'bin')
    entry.mkdir(parents=True)
    names = {'chromium_browser': 'chromium-browser', 'google_chrome': 'google-chrome'}
    pinned = entry / names.get(layout, 'chromium')
    if layout == 'compiled_launcher':
        pinned.symlink_to(sys.executable)  # a real compiled binary, not a script
    elif layout == 'debian_wrapper':
        (tmp_path / 'lib').mkdir()
        _fake_tool(tmp_path / 'lib', 'chromium', "echo 'launched debian'")
        wrapper = f'APPNAME=chromium\nLIBDIR=/usr/lib/$APPNAME\nexec {tmp_path}/lib/chromium "$@"'
        _fake_tool(entry, pinned.name, wrapper)
    elif launched is not None:
        _fake_tool(entry, pinned.name, f"echo 'launched {launched}'")
    image_path = f'{entry}:{tmp_path}/empty'
    discover = shlex.quote(_DISCOVER_BROWSER.format(path=shlex.quote(image_path)))
    run_pin = '\nif [ -n "$launch" ]; then "$launch" -c "print(\'launched compiled\')"; fi'
    script = f'launch=$(/bin/sh -c {discover}) || launch=\necho "launch=$launch"' + run_pin
    run = _run_snippet(script)
    assert run.returncode == 0, run.stdout + run.stderr
    assert f'launch={pinned if launched else ""}\n' in run.stdout, run.stdout
    if launched:
        assert f'launched {launched}' in run.stdout, run.stdout


@pytest.mark.skipif(os.geteuid() == 0, reason='root can enter any folder')
def test_browser_discovery_skips_a_path_entry_the_agent_cannot_enter(tmp_path: Path) -> None:
    """Discovery runs as the agent, so a Chromium in a folder only root can enter (say
    /root/.local/bin ahead of /usr/bin on PATH) is skipped, as main's lookup did, and the pin
    is one the agent can launch. Root resolving the same PATH would pin the private one."""
    from deepgym.sandboxes.desktop import _DISCOVER_BROWSER

    private, public = tmp_path / 'private', tmp_path / 'public'
    for folder, label in ((private, 'private'), (public, 'public')):
        folder.mkdir()
        _fake_tool(folder, 'chromium', f"echo 'launched {label}'")
    discover = _DISCOVER_BROWSER.format(path=shlex.quote(f'{private}:{public}'))
    private.chmod(0o000)  # the agent can't enter it
    try:
        run = subprocess.run(['/bin/sh', '-c', discover], capture_output=True, text=True)
    finally:
        private.chmod(0o755)
    assert run.stdout.strip() == str(public / 'chromium'), run.stdout + run.stderr


def test_lockdown_writes_the_chromium_policy_to_every_dir_and_inspects_no_binary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The managed policy lands in the dir every Chromium-family build reads (Chromium, Google
    Chrome, chromium-browser), root-owned, and the agent may write neither file nor folder.
    The browser is pinned by name lookup only: no ELF check, wrapper following or grep."""
    from deepgym.sandboxes.desktop import _POLICY_PATHS

    dg, client = _daytona_client(monkeypatch, _LOCKDOWN_OK, _STARTED_OK)
    with dg.session(ComputerUseEnvironment(task='t')) as session:
        session.start()
    prepare = next(c for c in client.boxes[0].events if '/usr/local/bin/xfce4-session' in c)
    unwritable = _POLICY_PATHS.split()
    for directory in (
        '/etc/chromium/policies/managed',
        '/etc/opt/chrome/policies/managed',
        '/etc/chromium-browser/policies/managed',
    ):
        assert directory in prepare
        # The file and the folder holding it are both on the agent's must-not-write list.
        assert directory in unwritable and f'{directory}/deepgym.json' in unwritable
    assert 'is not owned by root' in prepare and 'the agent can still write' in prepare
    # Discovery runs as the agent (so it skips what only root can reach); root makes the pin.
    assert 'for name in chromium chromium-browser google-chrome' in prepare
    assert f'launch=$({_CONTAINED_AGENT_PREFIX}' in prepare
    for inspection in ('177ELF', 'head -c', 'grep -qF /etc/chromium/policies', 'LIBDIR'):
        assert inspection not in prepare
