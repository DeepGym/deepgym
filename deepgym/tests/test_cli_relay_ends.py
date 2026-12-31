"""A run that ends, or a CLI that hangs up, ends its relayed requests at once, whatever each is
at: the model API is hung up on, and nothing is sent to it, or waited for, any more."""

import contextlib
import json
import socket
import socketserver
import ssl
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from deepgym import cli_relay
from deepgym.cli_host_login import HostRelay
from deepgym.cli_relay import MAX_IN_FLIGHT, Forwarder
from deepgym.cli_relay_exchange import Exchange
from tests.cli_relay_stand_ins import HOST_KEY, Disk, Local, certificates, polled
from tests.test_cli_runtime import _eventually

BEGUN = b'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nhel\r\n'


class ModelApi:
    """A model API that never gets to the end of an answer: it counts the requests that came whole
    and the connections that were hung up on, and leaves each request at *phase*."""

    def __init__(self, phase: str, tls: tuple[Path, Path, Path]) -> None:
        self.reached, self.requests, self.hung_up = [], [], []
        authority, certificate, key = tls
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certificate, key)
        api = self

        class Handler(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                line = self.request
                with contextlib.suppress(OSError):
                    if phase == 'waiting_behind_a_proxy':  # this is the proxy, and what it leads to
                        assert line.recv(65536).startswith(b'CONNECT ')
                        line.sendall(b'HTTP/1.1 200 Connection established\r\n\r\n')
                    if phase != 'tls_handshake':
                        line = context.wrap_socket(line, server_side=True)
                        received = b''
                        while not received.endswith(b'\r\n\r\n{}') and (part := line.recv(65536)):
                            received += part
                        if received:
                            api.requests.append(received)
                        if phase == 'answering':
                            line.sendall(BEGUN)
                    api.reached.append(self)
                    while line.recv(65536):
                        pass
                api.hung_up.append(self)

        self.server = socketserver.ThreadingTCPServer(('127.0.0.1', 0), Handler)
        self.server.daemon_threads = True
        self.server.socket.listen(64)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        here, headers = f'127.0.0.1:{self.server.server_address[1]}', {'x-api-key': HOST_KEY}
        url, proxy = f'https://{here}', None
        if phase == 'waiting_behind_a_proxy':
            url, proxy = 'https://127.0.0.1:1', f'http://{here}'
        self.relay = HostRelay(
            'anthropic', url, headers, {}, (), None, proxy=proxy, trust=(str(authority),)
        )


@pytest.fixture(scope='module')
def tls(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    """An authority's certificate, and a certificate and key it signed for this machine."""
    return certificates(tmp_path_factory.mktemp('tls'))


@pytest.fixture
def model_api(tls: tuple[Path, Path, Path]) -> Iterator[Callable[[str], ModelApi]]:
    started: list[ModelApi] = []

    def start(phase: str) -> ModelApi:
        started.append(ModelApi(phase, tls))
        return started[-1]

    yield start
    for api in started:
        api.server.shutdown()
        api.server.server_close()


def _forwarding(
    folder: Path,
    relay: HostRelay,
    count: int,
    disk: Disk | None = None,
    ending: threading.Event | None = None,
    client: httpx.Client | None = None,
) -> Forwarder:
    """A relay with *count* requests on their way, each in its own thread."""
    (folder / 'relay').mkdir()
    head = {'method': 'POST', 'target': '/v1/messages', 'headers': []}
    for number in range(count):
        (folder / 'relay' / f'{number}.taken').write_bytes(json.dumps(head).encode() + b'\n{}')
    sandbox = Local()
    sandbox._sandbox = disk or Disk()
    forwarder = Forwarder(relay, sandbox, str(folder), {'env': {}})
    forwarder._ending = ending or forwarder._ending
    forwarder._api.client = client or forwarder._api.client
    forwarder.take(polled(claimed=[[str(number), 2] for number in range(count)]))
    return forwarder


def _end(forwarder: Forwarder, how: str, count: int) -> None:
    if how == 'run_ends':
        forwarder.close()
    else:
        forwarder.take(polled(gone=[str(number) for number in range(count)]))


HOW = pytest.mark.parametrize('how', ['run_ends', 'cli_hangs_up'])


@HOW
@pytest.mark.parametrize(
    'phase', ['tls_handshake', 'waiting', 'answering', 'waiting_behind_a_proxy']
)
def test_every_request_is_hung_up_on_at_once_whatever_it_is_at(
    tmp_path, model_api, caplog, how, phase
) -> None:
    api = model_api(phase)
    forwarder = _forwarding(tmp_path, api.relay, 3)
    assert _eventually(lambda: len(api.reached) == 3)

    began = time.monotonic()
    _end(forwarder, how, 3)
    assert time.monotonic() - began < 5  # and not the 30 seconds a write to the sandbox may take

    assert _eventually(lambda: len(api.hung_up) == 3)
    assert _eventually(lambda: forwarder.room()[0] == MAX_IN_FLIGHT)
    assert 'no answer from the model API' not in caplog.text  # it was the relay that hung up


@HOW
@pytest.mark.parametrize('through', ['later', 'just_as_it_is_stopped'])
def test_a_request_still_connecting_is_never_sent(
    tmp_path, model_api, monkeypatch, how, through
) -> None:
    api = model_api('waiting')
    connect, asked, let = socket.create_connection, threading.Event(), threading.Event()

    def slowly(*args: object, **options: object) -> socket.socket:
        asked.set()
        assert let.wait(30)
        return connect(*args, **options)

    monkeypatch.setattr(socket, 'create_connection', slowly)
    stop = Exchange.stop

    def stop_and_let_through(exchange: Exchange) -> None:
        stop(exchange)
        let.set()
        time.sleep(0.3)

    if through == 'just_as_it_is_stopped':
        monkeypatch.setattr(Exchange, 'stop', stop_and_let_through)
    forwarder = _forwarding(tmp_path, api.relay, 1)
    assert asked.wait(10)

    began = time.monotonic()
    _end(forwarder, how, 1)
    assert time.monotonic() - began < 5
    let.set()

    assert _eventually(lambda: api.hung_up and forwarder.room()[0] == MAX_IN_FLIGHT)
    assert api.requests == []


def test_a_run_that_ends_waits_for_what_is_being_written_to_the_sandbox(
    tmp_path, model_api, monkeypatch, caplog
) -> None:
    written, writing = [], threading.Event()

    class Slow(Disk):
        def upload(self, content: bytes, path: str) -> None:
            if path.endswith('/0.0'):
                writing.set()
                time.sleep(1)
            super().upload(content, path)
            written.append(path)

    forwarder = _forwarding(tmp_path, model_api('answering').relay, 1, Slow())
    assert writing.wait(10)
    forwarder.close()
    assert written[-1].endswith('/0.0')
    time.sleep(0.3)
    assert written[-1].endswith('/0.0')  # and nothing after it
    assert 'still being written' not in caplog.text


def test_a_run_that_ends_just_as_a_request_looks_whether_to_go_on_waits_for_what_it_writes(
    tmp_path, model_api
) -> None:
    api, order, closing = model_api('answering'), [], []

    class Ending(threading.Event):
        def is_set(self) -> bool:
            ended = super().is_set()
            # Once the request was sent, the next look is the one before a write.
            if api.requests and not closing:
                closing.append(threading.Thread(target=end))
                closing[0].start()
                time.sleep(0.3)
            return ended

    class Ordered(Disk):
        def upload(self, content: bytes, path: str) -> None:
            super().upload(content, path)
            if '/relay/' in path:
                order.append('written')

    def end() -> None:
        forwarder.close()
        order.append('ended')

    forwarder = _forwarding(tmp_path, api.relay, 1, Ordered(), Ending())
    assert _eventually(lambda: 'ended' in order)
    time.sleep(0.3)
    assert order[-1] == 'ended' and 'written' in order


def test_a_run_waits_only_so_long_for_the_sandbox_whatever_is_stuck_there(
    tmp_path, model_api, monkeypatch, caplog
) -> None:
    monkeypatch.setattr(cli_relay, '_CLOSE_WAIT_S', 1)
    writing, let = [], threading.Event()

    class Stuck(Disk):
        def upload(self, content: bytes, path: str) -> None:
            if '/relay/' in path:
                writing.append(path)
                let.wait(30)
            super().upload(content, path)

    forwarder = _forwarding(tmp_path, model_api('answering').relay, 3, Stuck())
    assert _eventually(lambda: len(writing) == 3)
    began = time.monotonic()
    forwarder.close()
    took = time.monotonic() - began
    let.set()
    assert took < 2.5  # one second for all three, not for each
    assert caplog.text.count('A relayed response was still being written after the run') == 3


class ProtocolError(Exception):
    """What the SOCKS library raises: no error of httpx's, which passes it on as it is."""


class SocksProxy(httpx.BaseTransport):
    """httpx through a SOCKS proxy that is still connecting to the model API: it reports the
    connection by that name, and waits on it for the proxy's word."""

    def __init__(self) -> None:
        self.reached = threading.Event()
        ours, self.proxy = socket.socketpair()
        self._stream = SimpleNamespace(get_extra_info={'socket': ours}.get)
        self._ours = ours

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        request.extensions['trace']('socks.connect_tcp.complete', {'return_value': self._stream})
        self.reached.set()
        assert self._ours.recv(1) == b''
        raise ProtocolError('Malformed reply')


@pytest.mark.parametrize('who', ['cli', 'proxy'])
def test_what_a_socks_proxy_still_connecting_ends_with_ends_no_run(tmp_path, who, caplog) -> None:
    relay = HostRelay('anthropic', 'http://127.0.0.1:1', {'x-api-key': HOST_KEY}, {}, (), None)
    socks = SocksProxy()
    forwarder = _forwarding(tmp_path, relay, 1, client=httpx.Client(transport=socks))
    assert socks.reached.wait(10)

    if who == 'cli':
        _end(forwarder, 'cli_hangs_up', 1)
    else:
        socks.proxy.close()

    assert _eventually(lambda: forwarder.room()[0] == MAX_IN_FLIGHT)
    forwarder.take(polled())  # and the run goes on: it would raise here
    answered = [path.read_bytes() for path in (tmp_path / 'relay').glob('0.0')]
    assert [b'"status": 502' in frame for frame in answered] == ([] if who == 'cli' else [True])
    assert ('no answer from the model API' in caplog.text) == (who == 'proxy')
