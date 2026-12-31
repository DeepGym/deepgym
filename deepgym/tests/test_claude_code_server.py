"""DeepGym's MCP server for a Claude Code on this machine: what it says to Claude Code, through the
small program that Claude Code starts for it, and which runs of Claude Code it lets count."""

from __future__ import annotations

import json
import queue
import shlex
import socket
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from socket import AF_UNIX
from typing import BinaryIO

import pytest

from deepgym import __version__, _mcp_pipe, claude_code_server
from deepgym.claude_code_server import Call, ToolServer
from deepgym.judge import SHORT_TEMP

TOOLS = [('bash', 'Runs it.', {'type': 'object'}), ('write_file', 'Writes it.', {'type': 'object'})]
NAMES = ['mcp__deepgym__bash', 'mcp__deepgym__write_file']
PROGRAM = f"behind DeepGym's tools: {shlex.join([sys.executable, '-I', _mcp_pipe.__file__])}. "


class Program:
    """The program that Claude Code starts, and the lines that come to DeepGym through it."""

    def __init__(self, server: ToolServer, arguments: tuple[str, ...], came: queue.Queue) -> None:
        self._server, self._came = server, came
        how = json.loads(arguments[1])['mcpServers']['deepgym']
        self.socket = Path(how['args'][-1])
        self.process = subprocess.Popen([how['command'], *how['args']], stdin=-1, stdout=-1)

    def says(self, line: bytes) -> None:
        self.process.stdin.write(line)
        self.process.stdin.flush()

    def asks(self, method: str, **params: object) -> Call | None:
        """Send a request. The call that DeepGym makes of it, if it is one."""
        asked = {'jsonrpc': '2.0', 'id': 7, 'method': method, 'params': params}
        self.says(f'{json.dumps(asked)}\n'.encode())
        return self.heard()

    def heard(self) -> Call | None:
        return self._server.takes(*self._came.get(timeout=20))

    def told(self) -> dict:
        """What comes back of a request."""
        answer = json.loads(self.process.stdout.readline())
        assert (answer.pop('jsonrpc'), answer.pop('id')) == ('2.0', 7)
        return answer


@contextmanager
def _started() -> Iterator[Program]:
    server, came = ToolServer(TOOLS), queue.Queue[tuple[bytes, BinaryIO]]()
    with server.listening(lambda *line: came.put(line)) as arguments:
        program = Program(server, arguments, came)
        late = threading.Timer(60, program.process.kill)  # An answer that never comes.
        late.start()
        try:
            with program.process:
                yield program
                program.process.stdin.close()
        finally:
            late.cancel()


@pytest.fixture
def program() -> Iterator[Program]:
    with _started() as program:
        yield program


def test_it_offers_the_tools_as_they_are(program: Program) -> None:
    assert program.asks('initialize', protocolVersion='2025-11-25', capabilities={}) is None
    assert program.told() == {
        'result': {
            'protocolVersion': '2025-11-25',
            'capabilities': {'tools': {}},
            'serverInfo': {'name': 'deepgym', 'version': __version__},
        }
    }
    program.says(b'{"jsonrpc": "2.0", "method": "notifications/initialized"}\n')
    assert program.heard() is None  # It wants no answer, and the next one is that of the next.
    program.asks('tools/list')
    whole = {'anthropic/maxResultSizeChars': 500_000}
    assert program.told() == {
        'result': {
            'tools': [
                {'name': name, 'description': does, 'inputSchema': takes, '_meta': whole}
                for name, does, takes in TOOLS
            ]
        }
    }


def test_a_call_is_answered_when_its_result_is_there(program: Program) -> None:
    about = {'claudecode/toolUseId': 'toolu_1'}
    call = program.asks('tools/call', name='bash', arguments={'command': 'ls'}, _meta=about)
    bare = program.asks('tools/call', name='bash')
    assert (call.name, call.arguments, call.block) == ('bash', {'command': 'ls'}, 'toolu_1')
    assert (bare.name, bare.arguments, bare.block) == ('bash', {}, None)

    program.asks('ping')
    assert program.told() == {'result': {}}
    call.answer('½ out \ud83d\n', failed=False)  # with half a character at its end
    bare.answer('Not executed', failed=True)

    said = [{'type': 'text', 'text': '½ out \ud83d\n'}]
    assert program.told() == {'result': {'content': said, 'isError': False}}
    assert program.told()['result']['isError'] is True


def test_what_it_does_not_know_it_says(program: Program) -> None:
    assert program.asks('prompts/list') is None
    assert program.told() == {'error': {'code': -32601, 'message': 'no prompts/list here'}}


@pytest.mark.parametrize('letter', ['x', '😀'], ids=['one-unit', 'two-units'])
def test_a_result_too_long_for_claude_code_keeps_its_start_and_its_end(
    letter: str, program: Program, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude Code counts as JavaScript does: an emoji is two."""
    monkeypatch.setattr(claude_code_server, 'MOST_CHARACTERS', 1000)
    fits = letter * (1000 // (len(letter.encode('utf-16-le')) // 2))
    for output in (fits, f'START{fits}END'):
        program.asks('tools/call', name='bash', arguments={}).answer(output, failed=False)
    whole, cut = (program.told()['result']['content'][0]['text'] for _ in range(2))

    start, note, end = cut.splitlines()
    assert whole == fits
    assert len(cut.encode('utf-16-le')) <= 2000
    assert (start[:6], end[-4:]) == (f'START{letter}', f'{letter}END')
    left_out = len(f'START{fits}END') - len(start) - len(end)
    assert note == (f'[{left_out} characters are left out here. Look at a large output in parts.]')


def test_a_line_that_was_cut_off_is_no_call() -> None:
    """Claude Code was ended in the middle of it."""
    server, came = ToolServer(TOOLS), queue.Queue()
    with server.listening(lambda *line: came.put(line)) as arguments:
        program = Program(server, arguments, came)
        program.says(b'{"id": 1, "method": "tools/call", "params": {"name": "ba')
        program.process.stdin.close()
        assert program.process.wait(timeout=20) == 0

    assert came.empty()


def test_a_call_of_one_that_is_gone_needs_no_answer(program: Program) -> None:
    call = program.asks('tools/call', name='bash', arguments={})
    program.process.stdin.close()
    program.process.wait(timeout=20)

    call.answer('late', failed=False)


def test_nothing_is_left_of_it_and_nobody_else_can_reach_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (far := tmp_path / ('far' * 30)).mkdir()
    monkeypatch.setattr(tempfile, 'tempdir', str(far))  # As long as the usual one of macOS.

    with _started() as program:
        program.asks('ping')
        assert program.socket.parent.stat().st_mode & 0o777 == 0o700
        assert len(str(program.socket)) < 100  # The most is 104 on macOS.
        assert program.process.poll() is None

    assert program.process.returncode == 0
    assert not program.socket.parent.exists()


def test_the_program_ends_when_deepgym_does() -> None:
    """Its socket closes then, however DeepGym ended. Claude Code can still be there."""
    with tempfile.TemporaryDirectory(dir=SHORT_TEMP) as folder, socket.socket(AF_UNIX) as deepgym:
        deepgym.bind(f'{folder}/tools')
        deepgym.listen()
        command = [sys.executable, '-I', _mcp_pipe.__file__, f'{folder}/tools']
        with subprocess.Popen(command, stdin=-1, stdout=-1) as program:
            deepgym.accept()[0].close()
            assert program.wait(timeout=20) == 0


@pytest.mark.parametrize(
    ('line', 'why'),
    [
        ({'tools': NAMES}, None),
        ({'tools': NAMES[::-1]}, None),
        ({'tools': [*NAMES, 'EndConversation']}, None),
        ({'tools': ['mcp__x__y', *NAMES, 'Bash']}, "is not DeepGym's: Bash, mcp__x__y. It could"),
        ({'tools': NAMES[:1]}, "DeepGym's tools (server: connected). The settings of"),
        ({'tools': [], 'mcp_servers': []}, "DeepGym's tools (server: missing). The settings of"),
        ({'tools': [], 'mcp_servers': [{'name': 'deepgym', 'status': 'failed'}]}, PROGRAM),
        ({'permission_denials': []}, None),
        ({'permission_denials': [{'tool_name': NAMES[0]}]}, f'let its model call {NAMES[0]}. The'),
    ],
)
def test_a_run_counts_only_with_our_tools_and_all_of_them(line: dict, why: str | None) -> None:
    servers = [{'name': 'other', 'status': 'failed'}, {'name': 'deepgym', 'status': 'connected'}]

    refused = ToolServer(TOOLS).refused({'mcp_servers': servers, **line})

    if why is None:
        assert refused is None
    else:
        assert why in refused and refused.endswith('the agent anthropic-tool works without it')
