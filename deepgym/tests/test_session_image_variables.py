"""Which of the image's variables the agent's commands get: all those that its account can use."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from deepgym.exceptions import SandboxError
from deepgym.session import SandboxBackend
from tests.local_box import local_box_backend
from tests.test_sandboxes import _USERS, FakeSandbox

CACHE = '/root/.cache/go-build'
LOOK = 'stat -L'
CLOSED, ONLY_READ, OPEN = 0o600, 0o100, 0o300


def box(image: str, *answers: tuple[str, str]) -> FakeSandbox:
    """A sandbox whose *image* sets that. Only root can enter root's home in it."""
    closed = (LOOK, f'Welcome\0x{CACHE}\0-/go\0')  # after what a login shell prints
    return FakeSandbox(True, [_USERS, ('/usr/bin/env -0', image), closed, *answers])


@pytest.mark.skipif(os.geteuid() == 0, reason='no folder is closed to root')
@pytest.mark.parametrize(
    ('mode', 'left'),
    [(CLOSED, []), (ONLY_READ, ['HF_HOME', 'CARGO_HOME', 'JAVA_TOOL_OPTIONS']), (OPEN, None)],
)
def test_what_the_agents_account_cant_use_falls_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: int, left: list[str] | None
) -> None:
    backend, _ = local_box_backend(tmp_path, monkeypatch)
    home = tmp_path / 'root'
    home.mkdir()
    (tmp_path / 'link').symlink_to(home / '.cache')
    inside = {
        'GOCACHE': f'{home}/not/there/yet',
        'HF_HOME': str(home),
        'CARGO_HOME': f'{tmp_path}/link/cargo',
        'JAVA_TOOL_OPTIONS': f'-Xmx1g -javaagent:{home}/agent.jar',
    }
    outside = {'MODE': 'test', 'EMPTY': '', 'SELF': __file__, 'TEMP': str(tmp_path)}
    outside |= dict.fromkeys(('DATA', 'UV_CACHE_DIR'), f'{tmp_path}/not/there/yet')
    # No tool makes that folder, and what the file starts can be the agent's.
    lost = {'TMPDIR': f'{tmp_path}/not/there/yet', 'BASH_ENV': __file__}
    backend.image_env = {**inside, **outside, **lost, 'NODE_PATH': f'{home}/lib:/usr/lib'}
    home.chmod(mode)
    try:
        given = backend.command_env
    finally:
        home.chmod(0o700)
    image = {name: backend.image_env[name] for name in (inside if left is None else left)}
    lists = {'NODE_PATH': '/usr/lib' if mode == CLOSED else f'{home}/lib:/usr/lib'}
    assert given == {**outside, **image, **lists, **backend._agent_env}


def test_it_is_looked_up_once_and_only_if_a_variable_names_a_path() -> None:
    plain = box('PATH=/usr/bin\0MODE=test\0TZ=Europe/Berlin\0')
    paths = box(f'GOCACHE={CACHE}\0GOPATH=/go\0')
    for sandbox in (plain, paths):
        backend = SandboxBackend(sandbox, isolate_processes=True)
        for _ in range(2):
            backend.exec('true', 60)
    assert not any(LOOK in command for command in plain.commands)
    (look,) = [command for command in paths.commands if LOOK in command]
    # Outside the agent's namespace, which is gone when a hook is the first to ask.
    assert '--reuid=997' in look and 'nsenter' not in look
    assert ' GOPATH=/go ' in paths.commands[-1] and CACHE not in paths.commands[-1]


def test_a_look_that_does_not_run_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend, _ = local_box_backend(tmp_path, monkeypatch)
    backend.image_env, backend._agent_drop = {'DATA': '/data'}, 'false'
    with pytest.raises(SandboxError, match="Could not check the image's paths"):
        backend.exec('true', 60)


@pytest.mark.parametrize('user', ['root', 'app'])
def test_an_agent_with_the_images_own_user_keeps_them_all(user: str) -> None:
    uid = 0 if user == 'root' else 1001
    image = f'GOCACHE={CACHE}\0BASH_ENV=/etc/start.sh\0'
    sandbox = box(image, ('getent passwd', f'{uid}:{uid}:/home/{user}'))
    SandboxBackend(sandbox, vm_user=user).exec('true', 60)
    assert f' GOCACHE={CACHE} BASH_ENV=/etc/start.sh ' in sandbox.commands[-1]
    assert not any(LOOK in command for command in sandbox.commands)
