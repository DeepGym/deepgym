"""The task reaches Claude Code and Codex on their stdin, not in their command line. Linux starts no
program with an argument of 128 KiB, and a command line can be read, and found, by any process."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from deepgym import _cli_worker
from deepgym.agents import Budget, ClaudeCodeAgent, CodexAgent
from deepgym.agents.cli import _CliAgent
from deepgym.agents.versions import SUPPORTED_CLIS
from deepgym.factory.stand_in_model import Answering, served
from tests.claude_model import says, sends

pytestmark = pytest.mark.skipif(sys.platform != 'linux', reason='as in a sandbox')

_AGENTS = {
    'anthropic': ClaudeCodeAgent(model='claude-opus-5-6', api_key='made-up', host_relay=True),
    'openai': CodexAgent(model='gpt-5.5', api_key='made-up', host_relay=True),
}
_LONG = 'Peel the Kumquat.\n' * 12_000
_STAND_IN = """#!{python}
import fcntl, json, os, sys
if sys.argv[1:] == ['--version']:
    sys.exit(print({version!r}))
given = {{
    'argv': sys.argv[1:],
    'stdin': sys.stdin.buffer.read().decode(),
    'file': os.readlink('/proc/self/fd/0'),
    'writable': bool(fcntl.fcntl(0, fcntl.F_GETFL) & (os.O_WRONLY | os.O_RDWR)),
    'left': os.listdir({folder!r}),
}}
print(json.dumps(given))
"""


def _supervise(folder: Path, config: dict) -> tuple[dict, str]:
    """Run the supervisor on *config* in *folder*; return its status and what the CLI printed."""
    config = {
        **{'timeout': 60, 'namespace': [], 'vm_context': False, 'prefix': []},
        **{'cwd': str(folder), 'version_env': config['env'], 'install_command': 'npm'},
        **config,
    }
    (folder / 'request.json').write_text(json.dumps(config))
    worker = [sys.executable, '-I', _cli_worker.__file__, 'supervise', '.']  # a socket's short path
    subprocess.run(worker, cwd=folder, check=True, timeout=10)
    until = time.monotonic() + 70
    while not (folder / 'status.json').exists() and time.monotonic() < until:
        time.sleep(0.05)
    return json.loads((folder / 'status.json').read_text()), (folder / 'output').read_text()


def _given(folder: Path, agent: _CliAgent, task: str, **config: object) -> tuple[list[str], dict]:
    """The command line that *agent* asks for, and what a stand-in of its CLI gets of it."""
    release = SUPPORTED_CLIS[agent.provider]
    about = {'python': sys.executable, 'version': release.version, 'folder': str(folder)}
    cli = folder / release.command
    cli.write_text(_STAND_IN.format(**about))
    cli.chmod(0o755)
    argv = list(agent._argv(task, Budget()))
    env = {'PATH': f'{folder}:/usr/bin:/bin'}
    asked = {'provider': agent.provider, 'argv': argv, 'env': env}
    status, printed = _supervise(folder, {**asked, 'supported_version': release.version, **config})
    assert status['exit_code'] == 0, printed or status
    return argv[1:], json.loads(printed)


@pytest.mark.parametrize('agent', _AGENTS.values(), ids=_AGENTS)
@pytest.mark.parametrize(
    'task',
    [_LONG, '-', '--version', '\n\n two\r\nlines \n', 'Grüße \U0001f600'],
    ids=['long', 'dash', 'option', 'lines', 'unicode'],
)
def test_the_cli_reads_the_task_from_its_stdin(tmp_path: Path, agent: _CliAgent, task: str) -> None:
    argv, given = _given(tmp_path, agent, task)

    assert argv[-2:] == ['--', task]
    assert given['argv'] == [*argv[:-2], *(['--', '-'] if agent.provider == 'openai' else [])]
    assert given['stdin'] == task
    assert not given['writable'] and given['file'].endswith(' (deleted)')
    assert 'task' not in given['left']


@pytest.mark.parametrize('agent', _AGENTS.values(), ids=_AGENTS)
@pytest.mark.parametrize(
    'task',
    ['', ' \n\t ', '\ufeffPeel it.', 'Peel\nit \udcff.'],
    ids=['empty', 'blank', 'byte order mark', 'no UTF-8'],
)
def test_what_codex_takes_as_an_argument_only_stays_one(
    tmp_path: Path, agent: _CliAgent, task: str
) -> None:
    argv, given = _given(tmp_path, agent, task)
    assert (given['argv'], given['stdin'], given['file']) == (argv, '', '/dev/null')


def test_a_callers_own_command_line_stays_as_it_is(tmp_path: Path) -> None:
    argv, given = _given(tmp_path, _AGENTS['openai'], 'Peel it.', supported_version=None)
    assert (given['argv'], given['stdin'], given['file']) == (argv, '', '/dev/null')


def test_on_a_full_disk_the_task_stays_in_the_command_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def full(path: Path, data: bytes) -> None:
        with path.open('wb') as file:
            file.write(data[:3])
        raise OSError(28, 'No space left on device')

    monkeypatch.setattr(Path, 'write_bytes', full)
    argv = ['claude', '--print', '--', 'Peel it.']
    config = {'provider': 'anthropic', 'supported_version': '1'}
    with _cli_worker._stdin(tmp_path, config, argv) as stdin:
        assert stdin.read() == b'' and argv == ['claude', '--print', '--', 'Peel it.']
    assert not list(tmp_path.iterdir())


def _codex_events(item: dict) -> bytes:
    events = [
        {'type': 'response.created', 'response': {'id': 'resp'}},
        {'type': 'response.output_item.done', 'output_index': 0, 'item': item},
        {'type': 'response.completed', 'response': {'id': 'resp', 'usage': None}},
    ]
    return ''.join(f'event: {e["type"]}\ndata: {json.dumps(e)}\n\n' for e in events).encode()


def _orders(provider: str, command: str) -> tuple[bytes, bytes]:
    """The replies of a model that has *command* run, and then says that it is done."""
    if provider == 'anthropic':
        call = {'type': 'tool_use', 'id': 'toolu_1', 'name': 'Bash', 'input': {'command': command}}
        return sends(call, stop='tool_use')[2], says('Done.')[2]
    call = {'type': 'function_call', 'id': 'fc_1', 'call_id': 'call_1', 'name': 'exec_command'}
    said = {'type': 'output_text', 'text': 'Done.', 'annotations': []}
    return (
        _codex_events({**call, 'arguments': json.dumps({'cmd': command})}),
        _codex_events({'type': 'message', 'id': 'msg', 'role': 'assistant', 'content': [said]}),
    )


@pytest.mark.parametrize(
    'provider',
    [
        pytest.param(
            provider,
            marks=pytest.mark.skipif(
                not shutil.which(release.command), reason=f'{release.command} is not installed'
            ),
        )
        for provider, release in SUPPORTED_CLIS.items()
    ],
)
def test_the_real_cli_hands_it_to_the_model_and_to_no_command(
    tmp_path: Path, provider: str
) -> None:
    """A command finds its own stdin empty, and no process by a word of the task."""
    # In Claude Code's shell, a bare grep is a function of its own that finds nothing in /proc.
    look = "{ readlink /proc/self/fd/0; command grep -l 'Kumq[u]at' /proc/[0-9]*/cmdline; } > seen"
    replies = iter(_orders(provider, look))
    asked: list[bytes] = []

    class Model(Answering):
        def do_GET(self) -> None:  # noqa: N802
            self.send('application/json', b'{}', 426)  # Codex asks for a WebSocket first.

        def do_POST(self) -> None:  # noqa: N802
            asked.append(self.rfile.read(int(self.headers['content-length'])))
            self.send('text/event-stream', next(replies))

    release = SUPPORTED_CLIS[provider]
    argv = list(_AGENTS[provider]._argv(_LONG, Budget()))
    env = {'PATH': os.environ['PATH'], 'HOME': str(tmp_path), 'IS_SANDBOX': '1'}
    with served(Model) as (url, proxies, _):
        if provider == 'anthropic':
            env |= {'ANTHROPIC_BASE_URL': url, 'ANTHROPIC_API_KEY': 'made-up'}
        else:
            argv[-2:-2] = ['--config', f'openai_base_url="{url}/v1"']
            env |= {'CODEX_API_KEY': 'made-up'}
        found = subprocess.run([release.command, '--version'], capture_output=True, text=True)
        version = _cli_worker.parse_cli_version(found.stdout.strip())
        status, printed = _supervise(
            tmp_path,
            {
                'provider': provider,
                'argv': argv,
                'env': env | proxies,
                'supported_version': version,
            },
        )

    assert status['exit_code'] == 0, printed[-2000:]
    assert (tmp_path / 'seen').read_text() == '/dev/null\n'
    assert len(asked) == 2 and all(json.dumps(_LONG)[1:-1].encode() in body for body in asked)
