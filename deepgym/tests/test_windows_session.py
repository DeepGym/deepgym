"""Windows desktop sessions (os='windows') end to end, against the stand-in Daytona in
windows_stand_in.py: setup in the desktop session, the stop, the capture, and the verifier in
a Linux grader sandbox. Which failures are judged 0 is in test_windows_verdicts.py; no
live sandbox here (see test_windows_live.py)."""

import gzip
import ipaddress
import re
import tarfile
import types

import pytest

from deepgym import Action, ComputerUseEnvironment, DeepGym
from deepgym.exceptions import ActionError, IncompatibleTaskError, SandboxError
from deepgym.models import MultiTurnEnvironment, VolumeMount
from deepgym.sandboxes import TRUSTED_PATH
from deepgym.session import Session
from deepgym.windows_scripts import EGRESS_WAIT_S, REACH_OUTSIDE
from tests.test_sandboxes import _LOCKDOWN_OK, _STARTED_OK, _daytona_client
from tests.windows_stand_in import ARCHIVE, VERIFY, WORKDIR, windows_client

daytona = pytest.importorskip('daytona')

VERIFIER = "import json\nprint(json.dumps({'score': 1.0, 'passed': True}))  # VERIFIER-CODE\n"
BAD_GATEWAY = daytona.DaytonaBadGatewayError('down', status_code=502)
UNPACK = 'def unpack('  # only the grader's limited unpack of the capture runs this


def _env(**update: object) -> ComputerUseEnvironment:
    return ComputerUseEnvironment(
        task='Save a note', os='windows', snapshot='gym-snapshot', final_verifier_code=VERIFIER,
        setup_script='Start-Process notepad.exe', files={'data/in.txt': 'input'}, **update,
    )  # fmt: skip


def test_an_episode_runs_in_the_desktop_and_is_graded_in_a_linux_sandbox(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def never_on_the_host(*args: object, **kwargs: object) -> None:
        raise AssertionError('the host unpacked the capture')

    monkeypatch.setattr(tarfile, 'open', never_on_the_host)
    monkeypatch.setattr(gzip, 'GzipFile', never_on_the_host)
    dg, client = windows_client(monkeypatch)
    with dg.session(_env()) as session:
        first = session.start()
        box = client.boxes[0]
        box.files[WORKDIR + 'note.txt'] = b'hello from deepgym'  # what the agent saved
        session.step(Action(action_type='click', x=5, y=6))
        session.reply('saved')
        result = session.score()

    assert first.screenshot == 'cG5n'
    assert result.passed, result.output
    scripts = box.scripts
    assert "icacls 'C:\\deepgym' /grant" in scripts[1]  # the desktop user may change it
    assert 'ConnectAsync($target, 443)' in scripts[2]  # the network is checked blocked
    assert box.files['C:\\deepgym\\data\\in.txt'] == b'input'
    assert "-Path 'C:\\deepgym\\data'" in scripts[3]
    # The user's TEMP points at its own folder, and Explorer reads it again in the session.
    assert any('HKEY_USERS' in script and "'TEMP', 'TMP'" in script for script in scripts)
    tasks = [event[1] for event in box.events if event[0] == 'task']
    assert 'SendMessageTimeout' in tasks[0] and "$ErrorActionPreference = 'Stop'" in tasks[0]
    assert tasks[1].endswith("Set-Location -LiteralPath 'C:\\deepgym'\nStart-Process notepad.exe")
    names = [event[1] if event[0] == 'exec' else event[0] for event in box.events]
    scripts_run = [next(i for i, name in enumerate(names) if script in name) for script in (
        'Disable-LocalUser', 'tar.exe')]  # fmt: skip
    order = [names.index('start'), names.index('click'), *scripts_run]
    assert order == sorted(order)  # the agent is stopped after its last action, then captured
    [stop] = [script for script in scripts if 'Disable-LocalUser' in script]
    assert 'logoff.exe $id' in stop and 'if ($left.Count)' in stop  # none may be left
    [pack] = [script for script in scripts if 'tar.exe' in script]  # captured once
    assert '[IO.FileAttributes]::ReparsePoint' in pack  # a folder link fails the capture
    assert 'is a link to a folder"; exit 1' in pack and pack.endswith("').Length\n")
    assert 'Move-Item -LiteralPath $part' in pack  # a pack sent twice leaves no torn archive
    grader = client.grader
    assert grader.params.snapshot is None and grader.params.network_block_all
    assert box.files[ARCHIVE] in grader.uploads.values()  # the capture, restored as it was
    [unpacked] = [command for command in grader.events if UNPACK in command]  # no GNU tar
    assert session._backend._graded._as_agent in unpacked  # by the agent user
    assert ' 100000 1073741824 ' in unpacked  # files, then bytes, then where
    # Its commands resolve on the trusted folders only, its modules in the stdlib only: nothing
    # the archive puts in the work directory runs, or makes a command go missing (126, 127).
    assert f'PATH={TRUSTED_PATH} ' in unpacked and ' python3 -I -S -c ' in unpacked
    assert not any('tar -xzpf' in command for command in grader.events)
    assert 'with the network blocked"; exit 1' in scripts[2]
    code = [data for data in grader.uploads.values() if b'VERIFIER-CODE' in data]
    assert code and not any(b'VERIFIER-CODE' in data for data in box.files.values())
    assert any(VERIFY in command for command in grader.events)
    assert client.deleted == ['windows-box'] and grader.events[-1] == 'deleted'


def test_the_verdict_is_the_grader_verifiers(monkeypatch: pytest.MonkeyPatch) -> None:
    dg, client = windows_client(monkeypatch)
    client.says('{"score": 0.0, "passed": false}')
    with dg.session(_env()) as session:
        session.start()
        session.step(Action(action_type='click', x=5, y=6))
        result = session.score()

    assert (result.score, result.passed, result.has_verdict) == (0.0, False, True)


@pytest.mark.parametrize(
    'update',
    [
        {'snapshot': None},
        {'image': 'python:3.12'},
        {'desktop': False, 'allowed_actions': frozenset({'done'})},
        {'setup_code': 'print(1)'},
        {'step_verifier_code': 'print(1)'},
        {'root_service_start': 'true'},
        {'stop_agent_before_grading': True},
        {'volumes': (VolumeMount(volume_id='v', mount_path='/data'),)},
        *({'allowed_actions': frozenset({'click', other, 'done'})} for other in (
            'bash', 'write_file', 'code')),
    ],
)  # fmt: skip
def test_a_windows_environment_refuses_what_needs_the_linux_sandbox(update: dict) -> None:
    fields = {'task': 't', 'os': 'windows', 'snapshot': 'gym', 'desktop': True, **update}
    fields.setdefault('allowed_actions', frozenset({'click', 'done'}))
    with pytest.raises(ValueError, match="os='windows'"):
        MultiTurnEnvironment(**fields)


def test_a_windows_session_needs_daytona() -> None:
    with pytest.raises(IncompatibleTaskError, match='Windows desktops need Daytona'):
        DeepGym(mode='local').session(_env())


def test_a_step_deadline_reaches_the_windows_desktop(monkeypatch: pytest.MonkeyPatch) -> None:
    dg, client = windows_client(monkeypatch)
    with dg.session(_env(timeout_per_step=30)) as session:
        session.start()
        session.step(Action(action_type='click', x=5, y=6), timeout=4)

    assert 0 < client.boxes[0].timeouts['click'] <= 4


def test_a_step_deadline_still_reaches_the_linux_desktop(monkeypatch: pytest.MonkeyPatch) -> None:
    dg, client = _daytona_client(monkeypatch, _LOCKDOWN_OK, _STARTED_OK)
    with dg.session(ComputerUseEnvironment(task='t')) as session:
        session.start()
        client.boxes[0].computer_use.keyboard = None  # the Linux stand-in has no keyboard
        session.step(Action(action_type='click', x=5, y=6), timeout=4)

    assert 'click' in client.boxes[0].events


def test_computer_use_starts_once_the_drop_after_boot_is_past(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Daytona's toolbox drops the request in flight about 12 s after a Windows sandbox
    boots, and a desktop call is sent once: the desktop starts past the drop, in start(),
    which is never judged, so no action of the agent's lands in it."""
    dg, client = windows_client(monkeypatch)
    readings = iter([100.0, 112.0])  # the backend made, then its desktop starting
    slept: list[tuple[float, int]] = []

    def sleep(seconds: float) -> None:  # and how often computer use had started by then
        slept.append((seconds, [event[0] for event in client.boxes[0].events].count('start')))

    clock = types.SimpleNamespace(monotonic=lambda: next(readings), sleep=sleep)
    monkeypatch.setattr('deepgym.windows_session._BOOT_DROP_S', 20.0)
    monkeypatch.setattr('deepgym.windows_session.time', clock)
    with dg.session(_env()) as session:
        session.start()

    assert slept == [(8.0, 0)]  # 20 s after the backend was made, before computer use
    assert ('start',) in client.boxes[0].events


def test_the_network_check_tries_public_addresses_past_a_resent_syn() -> None:
    targets = re.findall(r"'(\d+\.\d+\.\d+\.\d+)'", REACH_OUTSIDE)

    assert targets and all(ipaddress.ip_address(target).is_global for target in targets)
    # Windows sends a lost SYN again after 3 s: a shorter wait could pass an open network.
    assert EGRESS_WAIT_S > 3 and f'AddSeconds({EGRESS_WAIT_S})' in REACH_OUTSIDE


class _OwnBackend:
    """A desktop backend class of a caller's own, from before ``desktop_deadlines``."""

    sandbox_id = 'own'
    python = 'python3'

    def start_desktop(self) -> None:
        pass

    def act(self, action: Action) -> None:
        pass

    def screenshot(self) -> str:
        return 'cG5n'


def test_a_backend_that_names_no_deadlines_takes_none() -> None:
    session = Session(ComputerUseEnvironment(task='t'), _OwnBackend())
    session.start()

    with pytest.raises(ActionError, match='need a backend that takes them'):
        session.step(Action(action_type='click', x=5, y=6), timeout=4)


def test_the_backend_refuses_writes_outside_the_work_directory_and_command_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dg, _ = windows_client(monkeypatch)
    with dg.session(_env()) as session:
        backend = session._backend
        for path in ('..\\x.txt', 'C:\\Windows\\x.txt', '\\x.txt'):
            with pytest.raises(SandboxError, match='not a path inside'):
                backend.write_file(path, b'x')
        with pytest.raises(SandboxError, match='no command environment'):
            backend.exec('Get-Date', 30, env={'A': '1'})


@pytest.mark.parametrize(
    ('needle', 'said'),
    [
        ('icacls', 'nobody is logged on to the desktop'),
        # It fails closed: a sandbox that reaches outside is refused before the agent acts.
        ('ConnectAsync', 'reached 1.1.1.1 with the network blocked'),
    ],
)
def test_a_sandbox_that_fails_to_open_is_refused_and_deleted(
    monkeypatch: pytest.MonkeyPatch, needle: str, said: str
) -> None:
    dg, client = windows_client(monkeypatch)
    real_create = client.create

    def create(params: object, timeout: float = 60) -> object:
        box = real_create(params, timeout)
        box.answers[needle] = (1, said)
        return box

    monkeypatch.setattr(client, 'create', create)
    with pytest.raises(SandboxError, match=said):
        dg.session(_env())
    assert client.deleted == ['windows-box']


def test_close_deletes_the_windows_sandbox_first_and_says_when_one_stays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dg, client = windows_client(monkeypatch)
    session = dg.session(_env())
    session.start()
    session.score()
    client.linux.delete = lambda *args, **kwargs: (_ for _ in ()).throw(BAD_GATEWAY)

    with pytest.raises(SandboxError, match='Could not delete sandbox fake-daytona'):
        session.close()
    assert client.deleted == ['windows-box']  # deleted although the grader's delete failed

    session._backend._box.delete = lambda: False
    with pytest.raises(SandboxError, match='Could not delete sandbox windows-box'):
        session.close()
