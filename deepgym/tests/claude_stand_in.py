"""A stand-in Anthropic model on 127.0.0.1 for the real Claude Code, and a closed proxy: no
model call, no key and no network leave the machine."""

import json
import socketserver
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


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


class _Model(BaseHTTPRequestHandler):
    """Asks once for the Bash command *bash*, then ends the turn once a request carries its
    result. (*command* is the request's method, set by the base class.)"""

    bash = ''

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers.get('content-length') or 0)) or b'{}')
        if 'count_tokens' in self.path:
            return self._send('application/json', json.dumps({'input_tokens': 1}).encode())
        answered = any(
            isinstance(block, dict) and block.get('type') == 'tool_result'
            for turn in body.get('messages') or []
            if isinstance(turn.get('content'), list)
            for block in turn['content']
        )
        offered = {tool.get('name') for tool in body.get('tools') or []}
        block: dict = {'type': 'text', 'text': 'Done.'}
        if 'Bash' in offered and not answered:
            order = {'command': self.bash, 'description': 'Run the probe'}
            block = {'type': 'tool_use', 'id': 'toolu_probe', 'name': 'Bash', 'input': order}
        reply = {
            **{'id': 'msg_probe', 'type': 'message', 'role': 'assistant'},
            **{'model': body.get('model'), 'content': [block], 'stop_sequence': None},
            'stop_reason': 'tool_use' if block['type'] == 'tool_use' else 'end_turn',
            'usage': {'input_tokens': 1, 'output_tokens': 1},
        }
        if not body.get('stream'):
            return self._send('application/json', json.dumps(reply).encode())
        stream = ''.join(f'event: {e["type"]}\ndata: {json.dumps(e)}\n\n' for e in _events(reply))
        self._send('text/event-stream', stream.encode())

    def _send(self, kind: str, data: bytes) -> None:
        self.send_response(200)
        self.send_header('content-type', kind)
        self.send_header('content-length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


class _Closed(socketserver.StreamRequestHandler):
    """A proxy that answers every request with 502."""

    def handle(self) -> None:
        self.rfile.readline()
        self.wfile.write(b'HTTP/1.1 502 Bad Gateway\r\ncontent-length: 0\r\n\r\n')


@contextmanager
def stand_in(command: str) -> Iterator[dict[str, str]]:
    """Serve a model that runs *command* once, and yield the variables that point Claude Code
    at it and every other request at a closed proxy."""
    model = ThreadingHTTPServer(('127.0.0.1', 0), type('Model', (_Model,), {'bash': command}))
    proxy = socketserver.ThreadingTCPServer(('127.0.0.1', 0), _Closed)
    for server in (model, proxy):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    closed = f'http://127.0.0.1:{proxy.server_address[1]}'
    try:
        yield {
            'ANTHROPIC_BASE_URL': f'http://127.0.0.1:{model.server_address[1]}',
            **dict.fromkeys(('HTTPS_PROXY', 'HTTP_PROXY', 'https_proxy', 'http_proxy'), closed),
            **dict.fromkeys(('NO_PROXY', 'no_proxy'), '127.0.0.1,localhost'),
        }
    finally:
        for server in (model, proxy):
            server.shutdown()
            server.server_close()
