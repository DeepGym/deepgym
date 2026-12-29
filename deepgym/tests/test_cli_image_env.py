"""The commands of a CLI get what the image sets, and the CLI itself none of it."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym import cli_runtime
from deepgym.session import SandboxBackend
from tests.test_cli_relay_supervisor import RELAYED, _supervise
from tests.test_cli_runtime import request
from tests.test_sandboxes import _USERS, FakeSandbox

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

IMAGE = {
    'JAVA_HOME': '/opt/java',
    'QUOTES': """it's "two" $HOME `id` \\ x""",
    'LINES': 'one\ntwo\n',
    'EMPTY': '',
    'ACCENT': 'é ☃ \U0001f600 \x7f',
    'API_KEY': 'made-up',
    'CLAUDE_CODE_EFFORT_LEVEL': 'low',  # the CLI reads it too
}
LEFT_OUT = {'my.setting': 'a', 'UID': '7', 'IFS': ',', 'GIT_EDITOR': 'vim'}
"""One that a shell can't hold, one that bash lets nobody set, one that it never takes over, and one
that Claude Code sets."""
REFUSED = {'GROUPS': '5'}
"""Bash goes on without it, but the line fails."""
OURS = {'HOME': '/home/agent', 'PATH': '/opt/tool:/usr/bin:/bin'}


def supervised(
    monkeypatch: pytest.MonkeyPatch, folder: Path, **config: object
) -> tuple[list[str], dict[str, str]]:
    """The command line and the variables with which the supervisor starts a CLI on an image that
    sets *IMAGE* and a proxy. The CLI's program is not copied here."""
    (folder / '_cli_protect.py').write_text(
        'import os\ndef protect(config, directory): os.mkdir(config["program_dir"])\n'
    )
    image = {**IMAGE, **LEFT_OUT, 'HTTPS_PROXY': 'http://image:1', 'HOME': '/root', **REFUSED}
    base = {'argv': ['claude', '--', 'a task'], 'env': OURS, 'image_env': image, 'protect': True}
    with monkeypatch.context() as stood_in:
        seen = _supervise(stood_in, folder, {**base, 'program_dir': f'{folder}/copies', **config})
    assert seen['status'].get('error') is None
    return seen['started'][-1], seen['env']


def test_claude_codes_commands_get_them_from_a_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    argv, env = supervised(monkeypatch, tmp_path)
    assert argv == ['setpriv', 'claude', '--', 'a task']
    assert not {*IMAGE, *LEFT_OUT} & {*env} and env['HOME'] == OURS['HOME']
    assert env['HTTPS_PROXY'] == 'http://127.0.0.1:24680'

    ran = subprocess.run(
        [env['CLAUDE_CODE_SHELL'], '-c', '. "$CLAUDE_ENV_FILE" && /usr/bin/env -0'],
        env=env,
        capture_output=True,
    )

    got = dict(item.split('=', 1) for item in ran.stdout.decode().split('\0') if item)
    assert not ran.stderr and got.items() >= {**env, **IMAGE}.items()
    assert not {*LEFT_OUT} & {*got}


@pytest.mark.parametrize('config', [{}, RELAYED], ids=['key-in-the-sandbox', 'host-relay'])
def test_codexs_commands_get_them_from_its_command_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, config: dict[str, object]
) -> None:
    task = '--'  # only the first one ends the options
    codex = {'provider': 'openai', 'argv': ['codex', 'exec', '--', task]}
    argv, env = supervised(monkeypatch, tmp_path, **{**config, **codex})
    given = argv.pop(4)
    assert argv == ['setpriv', 'codex', 'exec', '--config', '--', task]
    policy = tomllib.loads(given)['shell_environment_policy']['set']
    ours = {'HTTPS_PROXY', 'HOME'} & {*env}
    assert policy.keys() == {*IMAGE, *LEFT_OUT, *REFUSED, 'HTTPS_PROXY', 'HOME'} - ours
    assert policy.items() >= {**IMAGE, **LEFT_OUT}.items()
    assert not {*IMAGE, *LEFT_OUT, 'CLAUDE_ENV_FILE'} & {*env}


@pytest.mark.parametrize('config', [{'protect': False}, {'image_env': OURS}], ids=['wrapped', 'no'])
@pytest.mark.parametrize('provider', ['anthropic', 'openai'])
def test_else_nothing_is_added(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, provider: str, config: dict[str, object]
) -> None:
    argv, env = supervised(monkeypatch, tmp_path, provider=provider, **config)
    assert argv == ['setpriv', 'claude', '--', 'a task']
    assert not {'CLAUDE_ENV_FILE', 'CLAUDE_CODE_SHELL'} & {*env}


def test_they_are_those_that_the_agents_other_commands_get(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    box = FakeSandbox(False, [_USERS, ('/usr/bin/env -0', 'WORDS=two words\0BASH_ENV=/x\0')])
    staged: dict[str, bytes] = {}
    monkeypatch.setattr(box, 'upload', lambda content, path: staged.update({path: content}))
    packet = {'data': '', 'status': {'exit_code': 0, 'stop_reason': None}, 'started': True}
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: packet)
    backend = SandboxBackend(box)

    backend.run_cli(request(), lambda event: None)

    (sent,) = [content for path, content in staged.items() if path.endswith('request.json')]
    config = json.loads(sent)
    assert config['image_env'] == backend.command_env and 'WORDS' not in config['env']
    assert config['image_env']['WORDS'] == 'two words' and 'BASH_ENV' not in config['image_env']
