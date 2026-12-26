"""The folder that a sandbox starts its commands in can be gone once an agent has acted: a Harbor
agent is root by default, and may remove it while it works in another. DeepGym's own commands
therefore start in /."""

from __future__ import annotations

import base64
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.exceptions import SandboxError
from deepgym.models import Environment
from deepgym.sandboxes import ExecResult
from deepgym.session import SandboxBackend
from tests.docker_cli import exec_answering
from tests.e2b_exec_support import open_e2b
from tests.test_harbor_isolation import _ENCODED, _PASS
from tests.test_harbor_snapshot import Service, _task, snapshot_service  # noqa: F401
from tests.test_sandboxes import _USERS, FakeDaytona, FakeSandbox, provider_box

_GONE = "cwd '/home/user' does not exist"
"""What E2B says of a command that names no folder then."""


@pytest.mark.parametrize('snapshot', [True, False], ids=['from its snapshot', 'from its files'])
def test_a_harbor_run_is_graded_without_it(
    tmp_path: Path, service: Service, monkeypatch: pytest.MonkeyPatch, snapshot: bool
) -> None:
    """It is gone from when the agent runs on, there and in a grader that boots from there."""
    create, opened, refused = service.create, [], []

    def without(*, template: str, **options: object) -> object:
        box = create(template=template, **options)
        run, gone = box.commands.run, [bool(opened) and snapshot]

        def start(script: str, **options: object) -> object:
            if gone[0] and options.get('cwd') is None:
                refused.append(script)
                named = (sys.modules['e2b'].SandboxException,)
                raise type('InvalidArgumentException', named, {})(_GONE)
            gone[0] = gone[0] or '/agent.sh' in script
            return run(script, **options)

        box.commands.run = start
        opened.append(template)
        return box

    monkeypatch.setattr('e2b.Sandbox.create', without)
    if not snapshot:
        service.agent.answers += [_ENCODED, _PASS]
    task = _task(tmp_path) if snapshot else _task(tmp_path, 'artifacts=["/app/hello.txt"]')

    (result,) = DeepGym(mode='e2b').run_batch(task, ['true']).results

    assert len(opened) == 2 and refused == []
    assert result.has_verdict and result.passed


class _Without(FakeSandbox):
    """One whose own folder is *gone*."""

    gone = False

    def exec(self, command: str, *, cwd: str | None = None, **options: object) -> ExecResult:
        if self.gone and cwd is None:
            raise SandboxError(_GONE)
        return super().exec(command, cwd=cwd, **options)


@pytest.mark.parametrize(
    'call',
    [
        lambda backend: backend.write_file('a.txt', b'x'),
        lambda backend: backend.list_files(),
        lambda backend: backend.archive_workdir(),
        lambda backend: backend._check_path(),
    ],
    ids=['writing a file', 'listing files', 'packing them', "checking root's programs"],
)
def test_a_session_works_without_it(call: Callable[[SandboxBackend], object]) -> None:
    packed = base64.b64encode(b'packed').decode()
    box = _Without(True, [_USERS, ('os.fwalk', '{"files": 0}\n'), ('base64 ', packed)])
    backend = SandboxBackend(box)
    box.gone = True

    call(backend)


def test_e2bs_boot_command_and_the_question_for_its_daemon_name_theirs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for box, client in open_e2b(monkeypatch, tmp_path):
        folders, run = [], client.commands.run

        def noted(script: str, **options: object) -> object:
            folders.append(options.get('cwd'))
            return run(script, **options)

        client.commands.run = noted
        type(box)()
        client.plan = ['lost']
        with pytest.raises(SandboxError, match='may have run already'):
            box.exec('true', cwd='/tmp', timeout=30)
        assert folders == ['/', '/tmp', '/']


def test_so_does_an_upload_to_modal(monkeypatch: pytest.MonkeyPatch) -> None:
    box, _, _ = provider_box(monkeypatch, 'modal')
    folders: list[object] = []
    monkeypatch.setattr(box, 'exec', lambda command, **options: folders.append(options['cwd']))

    box.upload(b'x', '/tests/x')

    assert folders == ['/']


def test_so_does_one_to_daytona_where_the_image_has_a_user_of_its_own() -> None:
    """Root moves the file into place there."""
    pytest.importorskip('daytona')
    from deepgym.sandboxes.daytona import DaytonaSandbox

    daytona = FakeDaytona([('id -u', '/home/daytona/.deepgym')])
    box = DaytonaSandbox(daytona, Environment(task='t', verifier_code='return 1.0'))
    folders, run = [], box._sandbox.process.exec

    def noted(command: str, **options: object) -> object:
        folders.append(options['cwd'])
        return run(command, **options)

    box._sandbox.process.exec = noted
    box.upload(b'x', '/tests/x')

    assert folders == ['/']


def test_so_does_one_to_a_container(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    folders: list[str] = []

    def answer(argv: list[str], stdin: bytes | None) -> subprocess.CompletedProcess:
        folders.append(argv[argv.index('--workdir') + 1])
        return subprocess.CompletedProcess(argv, 0, b'', b'')

    box = exec_answering(monkeypatch, answer)
    box.upload(b'x', '/tests/x')
    box.upload(b'', '/tests/empty')

    assert folders == ['/', '/']
