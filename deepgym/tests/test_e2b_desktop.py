"""Linux desktop sessions on a stand-in E2B SDK."""

import base64
import re
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepgym import Action, ComputerUseEnvironment, DeepGym, MultiTurnEnvironment
from deepgym.exceptions import ActionError, DeepGymError, IncompatibleTaskError, SandboxError
from deepgym.sandboxes import TRUSTED_PATH
from tests.test_sandboxes import _LOCKED, FakeSandbox, _install, provider_box

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

Desktop = tuple[DeepGym, FakeSandbox, dict[str, object]]

_PNG = base64.b64encode(b'\x89PNG\r\n\x1a\nIEND\xaeB`\x82').decode()
_LOCK = ('gio-launch-desktop', _LOCKED)
_START = ('setsid Xvfb', _LOCKED)
_CAPTURE = ('scrot --pointer', _PNG)


@pytest.fixture
def desktop(monkeypatch: pytest.MonkeyPatch) -> Desktop:
    """Use the provider stand-in for VM creation and commands, with no SDK installed."""
    box, fake, created = provider_box(monkeypatch, 'e2b')
    monkeypatch.setattr(sys.modules['deepgym.sandboxes.e2b'], 'E2BSandbox', type(box))
    monkeypatch.setattr(box._sandbox, 'kill', fake.delete)
    _install(monkeypatch, 'e2b_desktop.main', {
        'Sandbox': SimpleNamespace(default_template='test-desktop'),
        'KEYS': {'ctrl': 'Control_L', 'enter': 'Return'},
    })  # fmt: skip
    monkeypatch.delitem(sys.modules, 'deepgym.sandboxes.e2b.desktop', raising=False)
    fake.commands.clear()
    created.clear()
    return DeepGym(mode='e2b'), fake, created


def test_desktop_uses_the_session_users_and_provider_lifecycle(
    desktop: Desktop,
) -> None:
    dg, fake, created = desktop
    fake.answers.extend(
        [_LOCK, _START, _CAPTURE, ('DEEPGYM_DEADLINE', '{"score":1,"passed":true}')]
    )
    env = MultiTurnEnvironment(
        task='t', desktop=True, setup_script='setup_app', final_verifier_code='print(1)'
    )
    with dg.session(env) as session:
        assert session.booted_image().name == created['template'] == 'test-desktop'
        assert created['allow_internet_access'] is False
        metadata = created['metadata']
        assert isinstance(metadata, dict) and metadata['deepgym_sandbox']
        assert session.start().screenshot == _PNG
        session.step(Action(action_type='bash', content='use_app'))
        assert session.score().passed
    seal, prepare, start, setup, capture, shell, verify = (
        next(c for c in fake.commands if part in c)
        for part in (
            'chmod -R go-w',
            _LOCK[0],
            _START[0],
            'setup_app',
            _CAPTURE[0],
            'use_app',
            'DEEPGYM_DEADLINE',
        )
    )
    assert fake.commands.index(seal) < fake.commands.index(prepare) < fake.commands.index(start)
    assert 'deepgym-chromium' in prepare and 'xfce4-terminal' in prepare
    assert '1024x768' in start and 'dbus-run-session -- xfce4-session' in start
    assert 'ps -C' in start and 'DISPLAY=:0' in start
    assert '-nolisten tcp' in start
    for command in (start, setup, capture, shell):
        assert '--reuid=997' in command and '--no-new-privs' in command
    assert '--reuid=996' in verify and '/opt/deepgym-verifier/' in verify
    assert fake.deleted


@pytest.mark.parametrize(
    ('action', 'args'),
    [
        (Action(action_type='click', x=0, y=7), 'mousemove 0 7 click 1'),
        (Action(action_type='right_click', x=8, y=0), 'mousemove 8 0 click 3'),
        (Action(action_type='double_click', x=4, y=5), 'mousemove 4 5 click --repeat 2 1'),
        (Action(action_type='move', x=1, y=2), 'mousemove 1 2'),
        (
            Action(action_type='drag', x=0, y=0, to_x=3, to_y=4),
            'mousemove 0 0 mousedown 1 mousemove 3 4 mouseup 1',
        ),
        (Action(action_type='key', content='Ctrl+Enter'), 'key Control_L+Return'),
        (Action(action_type='key', content='ctrl+a'), 'key Control_L+a'),
        (Action(action_type='key', content='PageDown'), 'key Page_Down'),
        *[
            (
                Action(action_type='scroll', content=d, amount=3, x=1, y=0),
                f'mousemove 1 0 click --repeat 3 {button}',
            )
            for d, button in zip(('up', 'down', 'left', 'right'), '4567', strict=True)
        ],
    ],
)
def test_inputs_keep_coordinates_and_deadlines(desktop: Desktop, action: Action, args: str) -> None:
    dg, fake, created = desktop
    fake.answers.extend([_LOCK, _START, _CAPTURE])
    with dg.session(ComputerUseEnvironment(task='t', image='custom')) as session:
        assert created['template'] == 'custom'
        session.start()
        result = session.step(action, timeout=2.5)
        assert result.observation.screenshot == _PNG
    sent, capture = fake.commands[-2:]
    assert f'xdotool {args}' in sent and '--reuid=997' in sent
    action_time, capture_time = (float(shlex.split(c)[2]) for c in (sent, capture))
    assert 0 < capture_time <= action_time <= 2.5
    assert fake.deleted


def test_text_is_one_argument_and_unknown_keys_or_null_bytes_are_rejected(
    desktop: Desktop,
) -> None:
    dg, fake, _ = desktop
    fake.answers.extend([_LOCK, _START, _CAPTURE])
    text = "it's $5\n--help & café"
    with dg.session(ComputerUseEnvironment(task='t')) as session:
        session.start()
        with pytest.raises(ActionError, match='Unknown key'):
            session.step(Action(action_type='key', content='ctrl+no_such_key'))
        with pytest.raises(ActionError, match='null byte'):
            session.step(Action(action_type='type', content='a\0b'))
        session.step(Action(action_type='type', content=text))
        command = fake.commands[-2]
        for _ in range(3):  # timeout, trusted shell, agent shell
            command = shlex.split(command)[-1]
        assert shlex.split(command) == ['xdotool', 'type', '--', text]
        with pytest.raises(ActionError):
            session.step(Action(action_type='bash', content='ls'))


def _screen(png: bytes) -> tuple[str, str]:
    """The answer to a screenshot: *png*, base64-encoded."""
    return 'scrot --pointer', base64.b64encode(png).decode()


@pytest.mark.parametrize(
    'answers',
    [
        [],
        [_LOCK],
        [_LOCK, _START],
        [_LOCK, _START, ('scrot --pointer', 'invalid!')],
        [_LOCK, _START, _screen(b'\x89PNG\r\n\x1a\ncut short')],
        [_LOCK, _START, _screen(b'GIF89a' + b'IEND\xaeB`\x82')],
    ],
    ids=['lockdown', 'startup', 'empty_screen', 'bad_screen', 'truncated_png', 'not_png'],
)
def test_failed_start_deletes_the_sandbox(desktop: Desktop, answers: list[tuple[str, str]]) -> None:
    dg, fake, _ = desktop
    fake.answers.extend(answers)
    with pytest.raises(SandboxError), dg.session(ComputerUseEnvironment(task='t')) as session:
        session.start()
    assert fake.deleted
    assert any('setsid Xvfb' in c for c in fake.commands) == (_LOCK in answers)
    assert any('scrot --pointer' in c for c in fake.commands) == (_START in answers)


def test_start_gets_the_setup_timeout_and_actions_the_step_timeout(desktop: Desktop) -> None:
    dg, fake, _ = desktop
    fake.answers.extend([_LOCK, _START, _CAPTURE])
    env = ComputerUseEnvironment(task='t', setup_timeout=111, timeout_per_step=7)
    with dg.session(env) as session:
        session.start()
        session.step(Action(action_type='click', x=1, y=1))
    lock, start, click = (
        next(c for c in fake.commands if part in c)
        for part in (_LOCK[0], _START[0], 'xdotool mousemove 1 1 click 1')
    )
    assert [shlex.split(c)[2] for c in (lock, start, click)] == ['111', '111', '7']


def test_windows_still_needs_daytona(
    desktop: Desktop,
) -> None:
    dg, _, created = desktop
    with pytest.raises(IncompatibleTaskError, match='Windows desktops need Daytona'):
        dg.session(ComputerUseEnvironment(task='t', os='windows', snapshot='windows'))
    assert not created


def test_a_missing_desktop_sdk_is_named_and_creates_no_sandbox(
    desktop: Desktop, monkeypatch: pytest.MonkeyPatch
) -> None:
    dg, fake, created = desktop
    for name in ('e2b_desktop', 'e2b_desktop.main'):
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(DeepGymError, match=r"need pip install 'deepgym\[e2b-desktop\]'"):
        dg.session(ComputerUseEnvironment(task='t'))
    assert not created and not fake.commands


def test_only_the_desktop_extra_installs_the_desktop_sdk() -> None:
    """Code sandboxes install without the desktop SDK and the pillow, requests and urllib3 it
    brings; the extra the missing-SDK message names installs both SDKs."""
    pyproject = Path(__file__).resolve().parents[1] / 'pyproject.toml'
    groups = tomllib.loads(pyproject.read_text('utf-8'))['project']['optional-dependencies']
    extras = {name: {re.split('[<>=;]', s)[0] for s in specs} for name, specs in groups.items()}
    assert 'e2b-desktop' not in extras['e2b']
    assert {'e2b', 'e2b-desktop'} <= extras['e2b-desktop'] & extras['all']


def test_boot_seals_programs_linked_from_the_desktop_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Run the provider's boot script on a PATH inside this test's directory."""
    _, fake, _ = provider_box(monkeypatch, 'e2b')
    script = shlex.split(fake.commands[0])[-1]
    folder = tmp_path / 'bin'
    folder.mkdir()
    target = tmp_path / 'code'
    target.write_text('#!/bin/sh\n')
    target.chmod(0o775)
    (folder / 'code').symlink_to(target)
    (folder / 'missing').symlink_to(tmp_path / 'missing')
    (folder / 'X11').symlink_to('.')
    shared = tmp_path / 'shared'  # a directory, not a program: left as it is
    shared.mkdir()
    shared.chmod(0o775)
    (folder / 'shared').symlink_to(shared)
    paths = '/usr/local ' + TRUSTED_PATH.replace(':', ' ')
    assert paths in script
    subprocess.run(['/bin/sh', '-c', script.replace(paths, shlex.quote(str(folder)))], check=True)
    assert target.stat().st_mode & 0o777 == 0o755
    assert shared.stat().st_mode & 0o777 == 0o775
