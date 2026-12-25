"""Stand-ins for the host relay's tests: a model API, the sandbox on this machine, and a relay
running between them with the runtime's own poll."""

import re
import socket
import socketserver
import ssl
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from deepgym import _cli_worker, cli_runtime
from deepgym._cli_relay_worker import handler
from deepgym.cli_host_login import HostRelay
from deepgym.cli_relay import Forwarder
from deepgym.exceptions import SandboxError
from tests.test_cli_runtime import _Shell

HOST_KEY = 'host-secret-key-a1b2c3d4e5'
# What a CLI sends, byte for byte, and what the model API must get: the same but for the
# key, which is the host's, Host, which names the upstream, and Connection, which is dropped.
SENT = (
    b'POST /v1/messages?beta=true HTTP/1.1\r\n'
    b'Accept: application/json\r\n'
    b'x-api-key: deepgym-host-relay\r\n'
    b'User-Agent: claude-cli/2.1.334 (external, sdk-cli)\r\n'
    b'anthropic-beta: claude-code-20250219,oauth-2025-04-20\r\n'
    b'X-Stainless-Retry-Count: 0\r\n'
    b'Connection: keep-alive\r\n'
    b'Host: 127.0.0.1:41234\r\n'
    b'Content-Length: 31\r\n'
    b'\r\n'
    b'{"model":"m-1","stream":true}\r\n'
)
Respond = Callable[[socketserver.StreamRequestHandler], None]


def certificates(folder: Path) -> tuple[Path, Path, Path]:
    """Make a certificate authority and a certificate it signed for 127.0.0.1, as a TLS proxy
    has: return the authority's file, and the certificate's and its key's."""

    def openssl(command: str) -> None:
        argv = ['openssl', *command.split()]
        subprocess.run(argv, cwd=folder, check=True, capture_output=True)

    (folder / 'ca.ext').write_text(
        '[ca]\nbasicConstraints=critical,CA:TRUE\nkeyUsage=critical,keyCertSign,cRLSign\n'
        'subjectKeyIdentifier=hash\n'
    )
    (folder / 'host.ext').write_text(
        'subjectAltName=IP:127.0.0.1\nbasicConstraints=critical,CA:FALSE\n'
        'keyUsage=critical,digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth\n'
        'authorityKeyIdentifier=keyid\nsubjectKeyIdentifier=hash\n'
    )
    openssl('req -newkey rsa:2048 -nodes -keyout ca.key -out ca.csr -subj /CN=stand-in-CA')
    openssl(
        'x509 -req -in ca.csr -signkey ca.key -out ca.pem -days 1 -extfile ca.ext -extensions ca'
    )
    openssl('req -newkey rsa:2048 -nodes -keyout host.key -out host.csr -subj /CN=127.0.0.1')
    openssl(
        'x509 -req -in host.csr -CA ca.pem -CAkey ca.key -CAcreateserial -out host.pem -days 1 '
        '-extfile host.ext'
    )
    return folder / 'ca.pem', folder / 'host.pem', folder / 'host.key'


def unreachable_url() -> str:
    """A loopback URL nothing listens on."""
    with socket.socket() as closed:
        closed.bind(('127.0.0.1', 0))
        return f'http://127.0.0.1:{closed.getsockname()[1]}'


class Upstream:
    """A stand-in model API: keeps each request as it came and answers with *respond*, over
    TLS with *tls* (a certificate file and its key's)."""

    def __init__(self, respond: Respond, tls: tuple[Path, Path] | None = None) -> None:
        self.requests: list[bytes] = []
        upstream = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                head = b''
                while not head.endswith(b'\r\n\r\n'):
                    line = self.rfile.readline()
                    if not line:
                        return
                    head += line
                length = re.search(rb'(?im)^content-length: *(\d+)', head)
                upstream.requests.append(head + self.rfile.read(int(length[1]) if length else 0))
                respond(self)

        context = None
        if tls is not None:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(*tls)

        class Server(socketserver.ThreadingTCPServer):
            request_queue_size = 64  # a run's requests can all come at once

            def get_request(self) -> tuple[socket.socket, object]:
                sock, address = super().get_request()
                return (context.wrap_socket(sock, server_side=True) if context else sock), address

        self.server = Server(('127.0.0.1', 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        scheme = 'https' if tls else 'http'
        self.url = f'{scheme}://127.0.0.1:{self.server.server_address[1]}'


def json_answer(body: bytes = b'{"id":"msg_1"}') -> Respond:
    """Answer as a model API answers a call that does not stream."""

    def respond(handler: socketserver.StreamRequestHandler) -> None:
        handler.wfile.write(
            b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nRequest-Id: req_1\r\n'
            b'Content-Length: %d\r\n\r\n%s' % (len(body), body)
        )

    return respond


class Disk:
    """The sandbox's file uploads, onto this machine's disk, each taking *seconds* as a
    provider's file call does; *kinds* keeps the kind of each frame written."""

    def __init__(self, seconds: float = 0) -> None:
        self.seconds = seconds
        self.kinds: list[bytes] = []

    def upload(self, content: bytes, path: str) -> None:
        time.sleep(self.seconds)
        self.kinds.append(content[:1])
        Path(path).write_bytes(content)


class Local(_Shell):
    """The run's sandbox on this machine: commands run in its shell, files land on its disk.
    *ended* keeps the failure a relay ended the run with."""

    cli_internet = False
    cli_web_search = False

    def __init__(self, seconds: float = 0) -> None:
        self._sandbox = Disk(seconds)
        self.ended: SandboxError | None = None


def polled(**parts: object) -> dict:
    """A poll's relay part that found *parts* and nothing else."""
    return {'claimed': [], 'refused': [], 'gone': [], 'failed': [], 'full': False, **parts}


@contextmanager
def running_relay(
    upstream: str, folder: Path, sandbox: Local | None = None, relay: HostRelay | None = None
) -> Iterator[tuple[int, Forwarder]]:
    """Run the sandbox side on a loopback port and the host side polling *folder* for it, as
    a run's polls do, until the relay ends the run or the block ends."""
    relay = relay or HostRelay('anthropic', upstream, {'x-api-key': HOST_KEY}, {}, (), None)
    serving = handler(folder, {'paths': relay.paths, 'limit': relay.limit})
    endpoint = socketserver.ThreadingTCPServer(('127.0.0.1', 0), serving)
    _cli_worker._take_many(endpoint)
    threading.Thread(target=endpoint.serve_forever, daemon=True).start()
    local = sandbox or Local()
    forwarder = Forwarder(relay, local, str(folder), {'env': {}})
    stop = threading.Event()

    def poll() -> None:
        while not stop.is_set():
            try:
                packet = cli_runtime._poll(local, str(folder), 0, forwarder.part())
                forwarder.take(packet['relay'])
            except SandboxError as exc:  # the run ends here
                local.ended = exc
                return
            time.sleep(0.02)

    poller = threading.Thread(target=poll, daemon=True)
    poller.start()
    try:
        yield endpoint.server_address[1], forwarder
    finally:
        stop.set()
        poller.join()
        forwarder.close()
        endpoint.shutdown()


def exchange(port: int, request: bytes) -> bytes:
    """Send *request* as a CLI would and return all of the answer."""
    with socket.create_connection(('127.0.0.1', port), timeout=60) as cli:
        cli.sendall(request)
        answer = b''
        while chunk := cli.recv(65536):
            answer += chunk
    return answer
