"""DeepGym's own MCP server, whose tools a Claude Code on this machine gives to its model.

Claude Code starts a small program for it (:mod:`deepgym._mcp_pipe`), which passes every message on
to this process through a socket in a folder that no other user can open. So a tool is run here, no
port is open, and nothing of it is left once Claude Code has ended.
"""

from __future__ import annotations

import contextlib
import json
import shlex
import socketserver
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, BinaryIO, NamedTuple

from deepgym import __version__, _mcp_pipe
from deepgym.agents.shell import ToolSpec
from deepgym.json_reading import read_json, whole_text
from deepgym.judge import SHORT_TEMP

Message = dict[str, Any]
"""A line of Claude Code's, or one for it."""

_NAME = 'deepgym'
MOST_CHARACTERS = 500_000
"""The most of a tool's result that Claude Code gives its model, and only if the tool asks for it
(``anthropic/maxResultSizeChars``), counted as JavaScript does. It keeps a longer one in a file on
this machine, where the model can't read it."""
_HARMLESS = {'EndConversation'}
"""What Claude Code may offer beside them, though not in such a run so far. It does nothing but end
the conversation, and no option takes it away."""
_LEFT_OUT = '\n[{} characters are left out here. Look at a large output in parts.]\n'
_LONGEST_CALL = 100_000_000
"""How long Claude Code waits for a tool's result, in milliseconds: the 28 hours that it has by
itself. Named, it also holds for a call of which nothing is heard, else half an hour."""
ENV = {
    # Its model gets every tool at once, with all of its description, and none from the login's
    # account, which a server of its own would add to those that it is told of.
    'ENABLE_TOOL_SEARCH': 'false',
    'CLAUDE_CODE_MAX_MCP_DESCRIPTION_LENGTH': '1000000',
    'ENABLE_CLAUDEAI_MCP_SERVERS': 'false',
    'CLAUDE_CODE_DISABLE_ARTIFACT': '1',
    # It says hello once, in the way that every version knows, and waits ten minutes for an answer:
    # a busy machine can take longer than its 30 seconds to start a program.
    'MCP_PROTOCOL_NEGOTIATION': 'legacy',
    'MCP_TIMEOUT': '600000',
}
"""What Claude Code has to be told for these tools beside the arguments."""


class Call(NamedTuple):
    """A call of a tool, whose result Claude Code waits for."""

    name: str
    arguments: object
    number: int | str
    to: BinaryIO
    block: str | None
    """The id of the block that makes it in the model's reply, None if Claude Code doesn't say."""

    def answer(self, output: str, *, failed: bool) -> None:
        """Give Claude Code the *output*: whole or, if it passes on no more, the start and the end
        with a word on that. *failed* is whether there was nothing to run."""
        units = output.encode('utf-16-le', 'surrogatepass')  # As JavaScript counts, 2 bytes each.
        if len(units) > 2 * MOST_CHARACTERS:
            half = 2 * ((MOST_CHARACTERS - len(_LEFT_OUT.format(len(output)))) // 2)
            start, end = (
                part.decode('utf-16-le', 'ignore') for part in (units[:half], units[-half:])
            )
            output = start + _LEFT_OUT.format(len(output) - len(start) - len(end)) + end
        content = [{'type': 'text', 'text': output}]
        _tell(self.to, self.number, result={'content': content, 'isError': failed})


class ToolServer:
    """A server that offers *tools* for one run. It answers what Claude Code asks about them, and
    hands on each call."""

    def __init__(self, tools: Sequence[ToolSpec]) -> None:
        self._tools = [
            {
                'name': name,
                'description': description,
                'inputSchema': schema,
                '_meta': {'anthropic/maxResultSizeChars': MOST_CHARACTERS},
            }
            for name, description, schema in tools
        ]
        self.names = [f'mcp__{_NAME}__{name}' for name, *_ in tools]
        """What Claude Code calls them."""

    @contextlib.contextmanager
    def listening(self, hears: Callable[[bytes, BinaryIO], object]) -> Iterator[tuple[str, ...]]:
        """Give the arguments that tell Claude Code of this server and let its model call the tools
        without asking anybody. *hears* gets each line of Claude Code's, and where the answer goes,
        for as long as the block lasts."""

        class Connection(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                for line in self.rfile:
                    if line.endswith(b'\n'):  # Else it was cut off by the end of Claude Code.
                        hears(line, self.wfile)

        with tempfile.TemporaryDirectory(prefix='dgb-', dir=SHORT_TEMP) as folder:
            path = str(Path(folder, 'tools'))
            with socketserver.ThreadingUnixStreamServer(path, Connection) as server:
                server.daemon_threads = True
                threading.Thread(target=server.serve_forever, daemon=True).start()
                command, *args = _program()
                how = {'command': command, 'args': [*args, path], 'timeout': _LONGEST_CALL}
                servers = json.dumps({'mcpServers': {_NAME: {'type': 'stdio', **how}}})
                try:
                    yield ('--mcp-config', servers, f'--allowedTools={",".join(self.names)}')
                finally:
                    server.shutdown()

    def refused(self, line: Message) -> str | None:
        """Why a run can't count in which Claude Code prints *line*: its model gets other tools than
        these alone, as the first line says, or may not call them, as the last one does."""
        rules = 'The settings of an organization can do that'
        match line:
            case {'tools': given} if {*self.names} - {*given}:
                servers = line.get('mcp_servers') or []
                states = {one.get('name'): one.get('status') for one in servers}
                state = states.get(_NAME, 'missing')
                why = f"does not give its model DeepGym's tools (server: {state}). {rules}"
                if state == 'failed':
                    program = shlex.join(_program())
                    why = f"got no answer from the program behind DeepGym's tools: {program}"
            case {'tools': given} if others := {*given} - _HARMLESS - {*self.names}:
                why = (
                    f"gives its model a tool that is not DeepGym's: {', '.join(sorted(others))}. "
                    'It could work on this machine, so the run was stopped. If a newer Claude Code '
                    'brought it, a newer DeepGym may know it. The settings of an organization can '
                    'add one too'
                )
            case {'permission_denials': [{'tool_name': name}, *_]}:
                why = f'did not let its model call {name}. {rules}'
            case _:
                return None
        return f'Your Claude Code {why}. With an API key, the agent anthropic-tool works without it'

    def takes(self, line: bytes, to: BinaryIO) -> Call | None:
        """The call that *line* makes. What else it asks for is answered here, by way of *to*."""
        match read_json(line):
            case {'method': 'tools/call', 'id': number, 'params': {'name': str(name), **given}}:
                block = (given.get('_meta') or {}).get('claudecode/toolUseId')
                return Call(name, given.get('arguments', {}), number, to, whole_text(block))
            case {'method': 'initialize', 'id': number, 'params': {'protocolVersion': version}}:
                about = {'name': _NAME, 'version': __version__}
                offers = {'protocolVersion': version, 'capabilities': {'tools': {}}}
                _tell(to, number, result={**offers, 'serverInfo': about})
            case {'method': 'tools/list', 'id': number}:
                _tell(to, number, result={'tools': self._tools})
            case {'method': 'ping', 'id': number}:
                _tell(to, number, result={})
            case {'method': method, 'id': number}:
                _tell(to, number, error={'code': -32601, 'message': f'no {method} here'})
        return None


def _program() -> list[str]:
    """What Claude Code starts. The place of the socket comes after it."""
    return [sys.executable, '-I', str(_mcp_pipe.__file__)]


def _tell(to: BinaryIO, number: int | str, **said: Message) -> None:
    """Answer the request *number*. One that has gone away needs no answer."""
    with contextlib.suppress(OSError, ValueError):
        to.write(f'{json.dumps({"jsonrpc": "2.0", "id": number, **said})}\n'.encode())
