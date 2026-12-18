"""How requests flow through the host relay, end to end on this machine: what ends a run when the
relay's side of the sandbox fails, what happens to a request whose CLI hangs up, and how many
requests are in flight at once."""

import base64
import errno
import json
import socket
import socketserver
import threading
import time
import tracemalloc

import pytest

from deepgym import _cli_relay_worker, cli_relay_retry
from deepgym._cli_relay_worker import handler
from deepgym.cli_host_login import HostRelay
from deepgym.cli_relay import MAX_IN_FLIGHT, Forwarder
from deepgym.cli_relay_exchange import _READ, Exchange
from deepgym.cli_relay_upstream import Upstream
from deepgym.exceptions import SandboxUnreachableError, is_infrastructure_failure
from deepgym.sandboxes import ExecResult
from tests.cli_relay_stand_ins import (
    HOST_KEY,
    SENT,
    Disk,
    Local,
    exchange,
    json_answer,
    polled,
    running_relay,
)
from tests.test_cli_runtime import _eventually


class _ReadFails(Local):
    """A sandbox whose read of a claimed request fails: with *failure* raised, else as a
    command that exits 1 (a sandbox out of memory, say)."""

    def __init__(self, failure: Exception | None = None) -> None:
        super().__init__()
        self.failure = failure

    def exec_trusted(self, command: str, timeout: int) -> ExecResult:
        if _READ in command:  # the read of one claimed request
            if self.failure is not None:
                raise self.failure
            return ExecResult(1, 'MemoryError')
        return super().exec_trusted(command, timeout)


class _UploadFails(Disk):
    """A sandbox where the first frame written fails, as on a full disk."""

    def upload(self, content: bytes, path: str) -> None:
        if '/relay/' in path and b'!' not in self.kinds:
            self.kinds.append(b'!')
            raise OSError(errno.ENOSPC, 'No space left on device')
        super().upload(content, path)


@pytest.mark.parametrize(
    ('sandbox', 'verdict'),
    [
        (_ReadFails(), True),
        (_ReadFails(SandboxUnreachableError('stand-in provider outage')), False),
    ],
    ids=['read-fails-in-the-sandbox', 'provider-unreachable'],
)
def test_a_request_the_host_cannot_read_ends_the_run(
    tmp_path, serve, monkeypatch, sandbox, verdict
) -> None:
    # Never an answer the CLI could read as the model API's failure, and never a wait for
    # ever: the run ends, scored unless the sandbox provider's transport failed throughout.
    monkeypatch.setattr(cli_relay_retry, 'RETRY_S', 1)
    upstream = serve(json_answer())
    with running_relay(upstream.url, tmp_path, sandbox) as (port, _):
        with socket.create_connection(('127.0.0.1', port), timeout=60) as cli:
            cli.sendall(SENT)
            assert _eventually(lambda: sandbox.ended is not None)
    assert 'failed on its side of the sandbox' in str(sandbox.ended)
    assert is_infrastructure_failure(sandbox.ended) is not verdict
    assert upstream.requests == []


def test_a_frame_the_host_cannot_write_ends_the_run_scored(tmp_path, serve) -> None:
    sandbox = Local()
    sandbox._sandbox = _UploadFails()
    with running_relay(serve(json_answer()).url, tmp_path, sandbox) as (port, _):
        with socket.create_connection(('127.0.0.1', port), timeout=60) as cli:
            cli.sendall(SENT)
            assert _eventually(lambda: sandbox.ended is not None)
    assert isinstance(sandbox.ended.__cause__, OSError)
    assert not is_infrastructure_failure(sandbox.ended)  # its own processes may have filled it


def test_a_frame_that_failed_keeps_its_place(tmp_path) -> None:
    sandbox = Local()
    sandbox._sandbox = _UploadFails()
    (tmp_path / 'relay').mkdir()
    relay = HostRelay('anthropic', 'http://127.0.0.1:1', {'x-api-key': HOST_KEY}, {}, (), None)
    one = Exchange('0', 1, sandbox, str(tmp_path), relay, Upstream(relay), threading.Event())
    with pytest.raises(OSError, match='No space'):
        one._send(b'H', b'{}')
    one._send(b'H', b'{}')
    assert [path.name for path in (tmp_path / 'relay').iterdir()] == ['0.0']


def test_a_frame_that_fails_once_its_request_is_stopped_ends_no_run(tmp_path) -> None:
    # The run ended, or the CLI hung up, while the frame was on its way: its failure is moot.
    ending = threading.Event()

    class Stopping(_UploadFails):
        def upload(self, content: bytes, path: str) -> None:
            ending.set()
            super().upload(content, path)

    sandbox = Local()
    sandbox._sandbox = Stopping()
    (tmp_path / 'relay').mkdir()
    head = {'method': 'GET', 'target': '/', 'headers': []}  # refused here: a frame goes back
    (tmp_path / 'relay' / '0.taken').write_bytes(json.dumps(head).encode() + b'\n')
    relay = HostRelay('anthropic', 'http://127.0.0.1:1', {'x-api-key': HOST_KEY}, {}, (), None)
    Exchange('0', 1, sandbox, str(tmp_path), relay, Upstream(relay), ending).run(lambda: None)
    assert sandbox._sandbox.kinds == [b'!']  # tried once, never sent again


def test_a_request_the_sandbox_cannot_hold_ends_the_run_scored(tmp_path, serve, monkeypatch):
    publish = _cli_relay_worker._publish

    def full(path, data: bytes) -> None:
        if path.name.endswith('.request'):
            raise OSError(errno.ENOSPC, 'No space left on device')
        publish(path, data)

    monkeypatch.setattr(_cli_relay_worker, '_publish', full)
    sandbox = Local()
    with running_relay(serve(json_answer()).url, tmp_path, sandbox) as (port, _):
        assert exchange(port, SENT) == b''  # the CLI's call broke off, with no answer
        assert _eventually(lambda: sandbox.ended is not None)
    assert 'its disk may be full' in str(sandbox.ended.__cause__)
    assert not is_infrastructure_failure(sandbox.ended)


def test_a_cli_that_hangs_up_stops_its_response_and_frees_its_place(tmp_path, serve) -> None:
    upstream_closed = threading.Event()

    def respond(handler: socketserver.StreamRequestHandler) -> None:
        handler.wfile.write(b'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n')
        if handler.connection.recv(1) == b'':  # a model still thinking, until the relay hangs up
            upstream_closed.set()

    sandbox = Local()
    with running_relay(serve(respond).url, tmp_path, sandbox) as (port, forwarder):
        with socket.create_connection(('127.0.0.1', port), timeout=60) as cli:
            cli.sendall(SENT)
            answer = b''
            while b'hello' not in answer:
                answer += cli.recv(65536)
        assert upstream_closed.wait(30)  # no more of the response is read, or paid for
        assert _eventually(lambda: forwarder.room() == (MAX_IN_FLIGHT, 2 * 128 * 1024 * 1024))
        assert _eventually(lambda: not list((tmp_path / 'relay').glob('0.*')))
    assert sandbox.ended is None  # the run goes on


def test_requests_in_flight_hold_their_place_and_bytes_until_they_end(tmp_path) -> None:
    released = threading.Event()

    class Held(Local):
        def exec_trusted(self, command: str, timeout: int) -> ExecResult:
            if _READ in command:  # read once released: a request the host refuses
                released.wait(30)
                head = json.dumps({'method': 'GET', 'target': '/', 'headers': []}).encode()
                return ExecResult(0, base64.b64encode(head + b'\n').decode())
            return super().exec_trusted(command, timeout)

    (tmp_path / 'relay').mkdir()
    relay = HostRelay('anthropic', 'http://127.0.0.1:1', {'x-api-key': HOST_KEY}, {}, (), None)
    forwarder = Forwarder(relay, Held(), str(tmp_path), {'env': {}})
    limit = relay.limit
    assert forwarder.room() == (MAX_IN_FLIGHT, 2 * limit)
    forwarder.take(polled(claimed=[['0', 10], ['1', 20]]))
    assert forwarder.room() == (MAX_IN_FLIGHT - 2, 2 * limit - 30)
    released.set()
    assert _eventually(lambda: forwarder.room() == (MAX_IN_FLIGHT, 2 * limit))
    forwarder.close()


def test_several_calls_are_forwarded_at_once(tmp_path, serve) -> None:
    # Each answer waits for all three requests to arrive: forwarded one at a time, they would
    # wait for ever.
    arrived = threading.Barrier(3, timeout=30)

    def respond(handler: socketserver.StreamRequestHandler) -> None:
        arrived.wait()
        json_answer()(handler)

    answers: list[bytes] = []
    with running_relay(serve(respond).url, tmp_path) as (port, _):
        callers = [
            threading.Thread(target=lambda: answers.append(exchange(port, SENT))) for _ in range(3)
        ]
        for caller in callers:
            caller.start()
        for caller in callers:
            caller.join(60)
    assert [answer[:15] for answer in answers] == [b'HTTP/1.1 200 OK'] * 3


def test_a_waiting_request_holds_none_of_its_body_in_the_sandbox(tmp_path) -> None:
    # Once staged for the host, a request's body is the host's: requests waiting for their
    # answers hold no copy in the sandbox's root process.
    serving = handler(tmp_path, {'paths': ['/v1/messages'], 'limit': 128 * 1024 * 1024})
    endpoint = socketserver.ThreadingTCPServer(('127.0.0.1', 0), serving)
    endpoint.daemon_threads = True
    threading.Thread(target=endpoint.serve_forever, daemon=True).start()
    body = b'x' * (8 * 1024 * 1024)
    request = b'POST /v1/messages HTTP/1.1\r\nContent-Length: %d\r\n\r\n' % len(body) + body
    clients = []
    tracemalloc.start()
    try:
        for _ in range(4):
            clients.append(socket.create_connection(('127.0.0.1', endpoint.server_address[1])))
            clients[-1].sendall(request)
        assert _eventually(lambda: len(list((tmp_path / 'relay').glob('*.request'))) == 4)
        time.sleep(0.5)  # each handler is waiting for its answer
        held, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        for number in range(4):  # each handler's answer: a failure, so it returns
            (tmp_path / 'relay' / f'{number}.0').write_bytes(b'X' + (0).to_bytes(8, 'big'))
        for client in clients:
            client.close()
        endpoint.shutdown()
        endpoint.server_close()
    assert held < len(body)  # less than one body, for four waiting


def test_a_frame_whose_upload_failed_in_transport_is_sent_again_at_its_place(
    tmp_path, serve, monkeypatch
) -> None:
    # A sandbox provider's file call drops now and then; that alone ends no run.
    monkeypatch.setattr(cli_relay_retry, '_FIRST_WAIT_S', 0.01)
    dropped = []

    class Flaky(Disk):
        def upload(self, content: bytes, path: str) -> None:
            if path.endswith('/relay/0.0') and len(dropped) < 2:
                dropped.append(path)
                raise ConnectionResetError('stand-in transport failure')
            super().upload(content, path)

    sandbox = Local()
    sandbox._sandbox = Flaky()
    with running_relay(serve(json_answer()).url, tmp_path, sandbox) as (port, _):
        answer = exchange(port, SENT)
    assert len(dropped) == 2
    assert answer.startswith(b'HTTP/1.1 200 OK') and answer.endswith(b'{"id":"msg_1"}')
    assert sandbox.ended is None


def test_a_frame_that_never_lands_ends_the_run_saying_why_and_after_how_long(
    tmp_path, serve, monkeypatch
) -> None:
    monkeypatch.setattr(cli_relay_retry, 'RETRY_S', 0.2)
    monkeypatch.setattr(cli_relay_retry, '_FIRST_WAIT_S', 0.01)

    class Down(Disk):
        def upload(self, content: bytes, path: str) -> None:
            if '/relay/' in path:
                raise ConnectionResetError('stand-in transport failure')
            super().upload(content, path)

    sandbox = Local()
    sandbox._sandbox = Down()
    with running_relay(serve(json_answer()).url, tmp_path, sandbox) as (port, _):
        with socket.create_connection(('127.0.0.1', port), timeout=60) as cli:
            cli.sendall(SENT)
            assert _eventually(lambda: sandbox.ended is not None)
    assert 'up to 0.2 s' in str(sandbox.ended)  # the run's error names the window
    assert 'stand-in transport failure' in str(sandbox.ended)
    assert is_infrastructure_failure(sandbox.ended)  # the provider's transport: no verdict


def test_a_cli_that_reads_its_response_slowly_still_gets_all_of_it(
    tmp_path, serve, monkeypatch
) -> None:
    # Only reading the request waits a limited time; writing the response back does not.
    monkeypatch.setattr(_cli_relay_worker, 'READ_WAIT_S', 0.2)
    body = b'x' * (16 * 1024 * 1024)  # more than the sockets hold: a write waits for the CLI
    with running_relay(serve(json_answer(body)).url, tmp_path) as (port, _):
        with socket.create_connection(('127.0.0.1', port), timeout=60) as cli:
            cli.sendall(SENT)
            time.sleep(1)  # reads nothing for five times the request's wait
            answer = b''
            while chunk := cli.recv(1024 * 1024):
                answer += chunk
    assert answer.endswith(body)
