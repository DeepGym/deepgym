"""A stand-in Anthropic model on 127.0.0.1 for the real Claude Code, and a closed proxy: no
model call, no key and no network leave the machine."""

import json
import shutil
import socketserver
import subprocess
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def _events(reply: dict) -> list[dict]:
    """*reply*, one message with one content block, as the stream of events the API sends."""
    block = reply['content'][0]
    if block['type'] == 'text':
        start, delta = {'type': 'text', 'text': ''}, {'type': 'text_delta', 'text': block['text']}
    else:
        start = block | {'input': {}}
        delta = {'type': 'input_json_delta', 'partial_json': json.dumps(block['input'])}
    stop = {'stop_reason': reply['stop_reason'], 'stop_sequence': None}
    return [
        {'type': 'message_start', 'message': reply | {'content': [], 'stop_reason': None}},
        {'type': 'content_block_start', 'index': 0, 'content_block': start},
        {'type': 'content_block_delta', 'index': 0, 'delta': delta},
        {'type': 'content_block_stop', 'index': 0},
        {'type': 'message_delta', 'delta': stop, 'usage': {'output_tokens': 1}},
        {'type': 'message_stop'},
    ]


Order = tuple[str, dict[str, object]]
"""A tool the model asks for, by name, and its input."""


class Answering(BaseHTTPRequestHandler):
    """Answers a request with one body, and logs nothing."""

    def send(self, kind: str, data: bytes, status: int = 200) -> None:
        self.send_response(status)
        self.send_header('content-type', kind)
        self.send_header('content-length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


class _Model(Answering):
    """Asks for each of *orders*, one per turn, then ends the turn once a request carries the
    result of the last."""

    orders: Sequence[Order] = ()

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers.get('content-length') or 0)) or b'{}')
        if 'count_tokens' in self.path:
            return self.send('application/json', json.dumps({'input_tokens': 1}).encode())
        answered = sum(
            isinstance(block, dict) and block.get('type') == 'tool_result'
            for turn in body.get('messages') or []
            if isinstance(turn.get('content'), list)
            for block in turn['content']
        )
        offered = {tool.get('name') for tool in body.get('tools') or []}
        block: dict = {'type': 'text', 'text': 'Done.'}
        if 'Bash' in offered and answered < len(self.orders):
            tool, given = self.orders[answered]
            block = {'type': 'tool_use', 'id': f'toolu_{answered}', 'name': tool, 'input': given}
        reply = {
            **{'id': 'msg_probe', 'type': 'message', 'role': 'assistant'},
            **{'model': body.get('model'), 'content': [block], 'stop_sequence': None},
            'stop_reason': 'tool_use' if block['type'] == 'tool_use' else 'end_turn',
            'usage': {'input_tokens': 1, 'output_tokens': 1},
        }
        if not body.get('stream'):
            return self.send('application/json', json.dumps(reply).encode())
        stream = ''.join(f'event: {e["type"]}\ndata: {json.dumps(e)}\n\n' for e in _events(reply))
        self.send('text/event-stream', stream.encode())


class _Closed(socketserver.StreamRequestHandler):
    """A proxy that answers every request with 502 and keeps its first line in *refused*."""

    refused: list[str]

    def handle(self) -> None:
        if line := self.rfile.readline():  # Nothing comes from a CLI that ends just then.
            self.refused.append(line.decode())
            self.wfile.write(b'HTTP/1.1 502 Bad Gateway\r\ncontent-length: 0\r\n\r\n')


def run_claude(
    argv: Sequence[str], workspace: Path, env: dict[str, str], *orders: Order, check: bool = True
) -> subprocess.CompletedProcess[str]:
    """Run the real Claude Code in *argv* with the environment *env* that DeepGym made for it, and
    a model that asks for each of *orders*."""
    # The keychain item named after the build's config folder, never the host's login.
    keychain = {'CLAUDE_SECURESTORAGE_CONFIG_DIR': env['CLAUDE_CONFIG_DIR']}
    with stand_in(*orders) as model:
        try:
            return subprocess.run(
                argv,
                cwd=workspace,
                env=env | model | keychain,
                stdin=subprocess.DEVNULL,
                check=check,
                capture_output=True,
                text=True,
            )
        finally:  # A build removes this folder when it ends, and Claude Code made it again.
            shutil.rmtree(env['CLAUDE_CODE_TMPDIR'], ignore_errors=True)


@contextmanager
def stand_in(*orders: Order) -> Iterator[dict[str, str]]:
    """Serve a model that asks for each of *orders* once, and yield the variables that point
    Claude Code at it and every other request at a closed proxy."""
    with served(type('Model', (_Model,), {'orders': orders})) as (url, proxies, _):
        yield {'ANTHROPIC_BASE_URL': url, **proxies}


@contextmanager
def served(handler: type[Answering]) -> Iterator[tuple[str, dict[str, str], list[str]]]:
    """Serve *handler* on 127.0.0.1, and yield its address, the variables that point every
    other request at a closed proxy, and the first line of each request that proxy refused."""
    refused: list[str] = []
    closed_to_all = type('Closed', (_Closed,), {'refused': refused})
    model = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    proxy = socketserver.ThreadingTCPServer(('127.0.0.1', 0), closed_to_all)
    for server in (model, proxy):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    closed = f'http://127.0.0.1:{proxy.server_address[1]}'
    try:
        yield (
            f'http://127.0.0.1:{model.server_address[1]}',
            {
                **dict.fromkeys(('HTTPS_PROXY', 'HTTP_PROXY', 'https_proxy', 'http_proxy'), closed),
                **dict.fromkeys(('NO_PROXY', 'no_proxy'), '127.0.0.1,localhost'),
            },
            refused,
        )
    finally:
        for server in (model, proxy):
            server.shutdown()
            server.server_close()
