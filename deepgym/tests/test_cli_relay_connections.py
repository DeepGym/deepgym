"""Each relayed request has a connection to the model API of its own: what ends one request, or
stops it, reaches that connection at once and never another request's."""

import contextlib
import errno
import json
import socket
import socketserver
import ssl
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

from deepgym._cli_relay_worker import DATA, END
from deepgym.cli_host_login import HostRelay
from deepgym.cli_relay_exchange import Exchange
from deepgym.cli_relay_upstream import Upstream, arrived
from tests.cli_relay_stand_ins import (
    HOST_KEY,
    SENT,
    Disk,
    Local,
    certificates,
    exchange,
    json_answer,
    running_relay,
)
from tests.test_cli_runtime import _eventually

HEAD = {'method': 'POST', 'target': '/v1/messages', 'headers': []}
BEGUN = b'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nhel\r\n'
REST = b'2\r\nlo\r\n0\r\n\r\n'


class _Sandbox(Disk):
    """Say with *asked* when the frame at *place* comes, and take it once *let* is set, or fail
    then with *failure*."""

    def __init__(self, place: str, failure: Exception | None = None) -> None:
        super().__init__()
        self.place, self.failure = place, failure
        self.asked, self.let = threading.Event(), threading.Event()

    def upload(self, content: bytes, path: str) -> None:
        if path.endswith(self.place):
            self.asked.set()
            assert self.let.wait(30)
            if self.failure is not None:
                raise self.failure
        super().upload(content, path)


def _relay(url: str, *trust: Path, proxy: str | None = None) -> HostRelay:
    files = tuple(map(str, trust))
    return HostRelay('anthropic', url, {'x-api-key': HOST_KEY}, {}, (), None, proxy, files)


def _claimed(folder: Path, number: str, disk: Disk, api: Upstream, relay: HostRelay) -> Exchange:
    """Request *number* as a poll claimed it, ready to run."""
    (folder / 'relay').mkdir(exist_ok=True)
    (folder / 'relay' / f'{number}.taken').write_bytes(json.dumps(HEAD).encode() + b'\n{}')
    sandbox = Local()
    sandbox._sandbox = disk
    return Exchange(number, 1, sandbox, str(folder), relay, api, threading.Event())


@pytest.mark.parametrize('ends', ['written', 'cli_hangs_up'])
def test_a_request_goes_on_when_the_one_before_it_ends(tmp_path, serve, ends) -> None:
    # The first answer has arrived whole, which frees its connection for whoever comes next, and
    # is still being written to the sandbox. The second request goes out in that time.
    begun, go_on = threading.Event(), threading.Event()

    def respond(handler: socketserver.StreamRequestHandler) -> None:
        if len(upstream.requests) == 1:
            json_answer()(handler)
            return handler.handle()  # its connection takes more requests, as a model API's does
        handler.wfile.write(BEGUN)
        begun.set()
        assert go_on.wait(30)
        handler.wfile.write(REST)

    upstream = serve(respond)
    relay = _relay(upstream.url)
    api = Upstream(relay)
    last = _Sandbox('/0.2')  # the end of the first answer
    first = _claimed(tmp_path, '0', last, api, relay)
    second = _claimed(tmp_path, '1', Disk(), api, relay)
    with ThreadPoolExecutor() as pool:
        ending = pool.submit(first.run, lambda: None)
        assert last.asked.wait(30)
        going = pool.submit(second.run, lambda: None)
        assert begun.wait(30)
        if ends == 'cli_hangs_up':
            first.gone = True
            first.stop()
        last.let.set()
        ending.result(30)
        go_on.set()
        going.result(30)

    places = sorted((tmp_path / 'relay').glob('1.[0-9]*'))
    frames = [(frame[:1], frame[9:]) for frame in map(Path.read_bytes, places)]
    assert b''.join(payload for kind, payload in frames if kind == DATA) == b'hello'
    assert frames[-1] == (END, b'')


def test_no_two_requests_share_a_connection_and_each_closes_with_its_response(serve) -> None:
    shared, closed = [], []

    def respond(handler: socketserver.StreamRequestHandler) -> None:
        json_answer()(handler)
        if handler.rfile.peek(1):
            shared.append(handler)
            return handler.handle()
        closed.append(handler)

    upstream = serve(respond)
    api = Upstream(_relay(upstream.url))

    def call(_: int) -> httpx.Response:
        response = api.send(HEAD, b'{}')
        assert b''.join(arrived(response)) == b'{"id":"msg_1"}'
        return response

    with ThreadPoolExecutor(9) as pool:  # a run's agent and its helpers, all at once
        responses = list(pool.map(call, range(400)))  # kept, so that nothing but their end closes

    assert shared == []
    assert _eventually(lambda: len(closed) == len(responses) == len(upstream.requests))


@pytest.fixture(scope='module')
def tls(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    """An authority's certificate, and a certificate and key it signed for this machine."""
    return certificates(tmp_path_factory.mktemp('tls'))


def test_no_connection_changes_the_tls_context_that_all_are_made_from(
    serve, monkeypatch, tls
) -> None:
    # OpenSSL frees what a change replaces, while a connection of another thread may be copying it.
    changes, change = [], ssl.SSLContext.set_alpn_protocols
    monkeypatch.setattr(
        ssl.SSLContext,
        'set_alpn_protocols',
        lambda context, protocols: (changes.append(protocols), change(context, protocols)),
    )
    authority, certificate, key = tls
    api = Upstream(_relay(serve(json_answer(), tls=(certificate, key)).url, authority))
    for _ in range(2):
        assert api.send(HEAD, b'{}').status_code == 200
    assert changes == [['http/1.1']]


@pytest.mark.parametrize('why', ['cli_hangs_up', 'run_ends', 'sandbox_is_full'])
def test_a_request_stopped_in_the_middle_hangs_up_on_the_model_api_at_once(
    tmp_path, serve, monkeypatch, tls, why
) -> None:
    hung_up = threading.Event()
    # Closing the connection wakes the thread that reads it on a Mac, and not on Linux: it has to
    # be shut down.
    shut, shutdown = [], socket.socket.shutdown
    monkeypatch.setattr(
        socket.socket, 'shutdown', lambda sock, how: (shutdown(sock, how), shut.append(how))
    )

    def respond(handler: socketserver.StreamRequestHandler) -> None:
        handler.wfile.write(BEGUN)
        with contextlib.suppress(OSError):
            handler.connection.recv(1)  # a model still thinking, until the relay hangs up
        hung_up.set()

    authority, certificate, key = tls
    upstream = serve(respond, tls=(certificate, key))
    relay = _relay(upstream.url, authority)
    full = OSError(errno.ENOSPC, 'No space left on device') if why == 'sandbox_is_full' else None
    disk = _Sandbox('/0.1', full)  # what has arrived so far
    request = _claimed(tmp_path, '0', disk, Upstream(relay), relay)
    with ThreadPoolExecutor() as pool:
        running = pool.submit(request.run, lambda: None)
        assert disk.asked.wait(30)
        disk.let.set()
        if why != 'sandbox_is_full':
            assert _eventually((tmp_path / 'relay' / '0.1').exists)
            assert not hung_up.is_set()
            request.gone = why == 'cli_hangs_up'
            if why == 'run_ends':
                request._ending.set()
            request.stop()
        assert hung_up.wait(5)
        assert running.exception(5) is full
    assert socket.SHUT_RDWR in shut


def test_a_host_with_no_file_descriptor_left_answers_as_if_it_could_not_connect(
    tmp_path, serve, monkeypatch
) -> None:
    def none_left(sock: socket.socket) -> socket.socket:
        raise OSError(errno.EMFILE, 'Too many open files')

    upstream, sandbox = serve(json_answer()), Local()
    monkeypatch.setattr(socket.socket, 'dup', none_left)
    with running_relay(upstream.url, tmp_path, sandbox) as (port, _):
        answer = exchange(port, SENT)
    assert answer.startswith(b'HTTP/1.1 502 Bad Gateway\r\n')
    assert upstream.requests == [] and sandbox.ended is None  # and the run goes on


def test_a_proxy_the_relay_cannot_use_is_refused_as_the_run_starts(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, 'socksio', None)  # what httpx speaks SOCKS with
    with pytest.raises(ImportError, match='SOCKS proxy'):
        Upstream(_relay('https://api.example', proxy='socks5://127.0.0.1:1'))
