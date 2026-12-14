"""The host relay end to end on this machine: the sandbox side's handler, the runtime's poll
and the host's forwarder, between a CLI that is a raw socket and a stand-in model API."""

import json
import socket
import socketserver
import threading
import time
from pathlib import Path

import httpx
import pytest

from deepgym import _cli_relay_worker, cli_host_login, cli_relay, cli_runtime
from deepgym.cli_host_login import HostRelay
from deepgym.cli_relay import Forwarder
from tests.cli_relay_stand_ins import (
    HOST_KEY,
    SENT,
    Disk,
    Local,
    exchange,
    json_answer,
    polled,
    running_relay,
    unreachable_url,
)
from tests.test_cli_runtime import _eventually, _Shell


def test_a_call_reaches_the_model_api_as_the_cli_sent_it_with_the_host_key(tmp_path, serve) -> None:
    upstream = serve(json_answer())
    with running_relay(upstream.url, tmp_path) as (port, forwarder):
        answer = exchange(port, SENT)
        # No timeout of the relay's own: a model may take long to its first byte.
        assert forwarder._api.client.timeout == httpx.Timeout(None)
    (received,) = upstream.requests
    netloc = upstream.url.removeprefix('http://').encode()
    # Host goes first, as an HTTP client puts it; nothing else moves, and nothing is added.
    expected = SENT.replace(b'x-api-key: deepgym-host-relay', b'x-api-key: ' + HOST_KEY.encode())
    expected = expected.replace(b'Connection: keep-alive\r\n', b'')
    expected = expected.replace(b'Host: 127.0.0.1:41234\r\n', b'').replace(
        b'HTTP/1.1\r\n', b'HTTP/1.1\r\nHost: ' + netloc + b'\r\n', 1
    )
    assert received == expected
    assert answer.startswith(b'HTTP/1.1 200 OK\r\n')
    assert b'Request-Id: req_1\r\n' in answer
    assert answer.endswith(b'\r\n\r\n{"id":"msg_1"}')
    assert HOST_KEY.encode() not in answer


def test_the_path_of_the_host_base_url_is_added_on_the_host(tmp_path, serve) -> None:
    upstream = serve(json_answer())
    with running_relay(f'{upstream.url}/gateway/anthropic', tmp_path) as (port, _):
        exchange(port, SENT)
    (received,) = upstream.requests
    assert received.startswith(b'POST /gateway/anthropic/v1/messages?beta=true HTTP/1.1\r\n')


def test_a_stream_reaches_the_cli_while_the_model_api_is_still_sending(tmp_path, serve) -> None:
    first_seen = threading.Event()

    def respond(handler: socketserver.StreamRequestHandler) -> None:
        handler.wfile.write(
            b'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n'
            b'Transfer-Encoding: chunked\r\n\r\n'
        )
        event = b'event: one\ndata: {}\n\n'
        handler.wfile.write(b'%x\r\n%s\r\n' % (len(event), event))
        # The rest is sent only once the CLI has the first event: a relay that held the
        # stream back would wait here for ever.
        assert first_seen.wait(60)
        event = b'event: two\ndata: {}\n\n'
        handler.wfile.write(b'%x\r\n%s\r\n0\r\n\r\n' % (len(event), event))

    with running_relay(serve(respond).url, tmp_path) as (port, _):
        with socket.create_connection(('127.0.0.1', port), timeout=60) as cli:
            cli.sendall(SENT)
            answer = b''
            while b'event: one' not in answer:
                answer += cli.recv(65536)
            first_seen.set()
            while not answer.endswith(b'0\r\n\r\n'):
                answer += cli.recv(65536)
    assert answer.index(b'event: one') < answer.index(b'event: two')
    assert answer.count(b'Transfer-Encoding') == 1  # the CLI's own framing, not the upstream's


def test_a_fast_stream_is_not_slowed_to_one_write_per_event(tmp_path, serve) -> None:
    events = [b'event: delta\ndata: {"n": %d}\n\n' % n for n in range(300)]

    def respond(handler: socketserver.StreamRequestHandler) -> None:
        handler.wfile.write(b'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n')
        for event in events:  # each its own chunk, as a model API sends them
            handler.wfile.write(b'%x\r\n%s\r\n' % (len(event), event))
        handler.wfile.write(b'0\r\n\r\n')

    sandbox = Local(seconds=0.05)  # 300 writes of 50 ms would hold the stream for 15 s
    with running_relay(serve(respond).url, tmp_path, sandbox) as (port, _):
        answer = exchange(port, SENT)
    assert answer.count(b'event: delta') == 300
    assert answer.index(b'{"n": 0}') < answer.index(b'{"n": 299}')
    assert sandbox._sandbox.kinds.count(b'D') < 30


@pytest.mark.parametrize(
    'line',
    [
        b'GET /v1/models HTTP/1.1',
        b'POST /v1/files HTTP/1.1',
        b'POST /v1/messages/../files HTTP/1.1',
        b'POST //evil.example/v1/messages HTTP/1.1',
        b'GET /v1/messages HTTP/1.1',
    ],
)
def test_the_relay_refuses_all_but_the_model_api_and_logs_it(tmp_path, serve, caplog, line) -> None:
    upstream = serve(json_answer())
    request = line + b'\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n'
    with running_relay(upstream.url, tmp_path) as (port, _):
        answer = exchange(port, request)
        assert _eventually(lambda: 'refused' in caplog.text)
    assert answer.startswith(b'HTTP/1.1 403 Forbidden\r\n')
    assert upstream.requests == []
    assert line.decode() in caplog.text


@pytest.mark.parametrize(
    ('change', 'status'),
    [
        ((b'Accept: application/json', b'Accept: one\x7ftwo'), b'400'),
        ((b'Content-Length: 31', b'Content-Length: 134217729'), b'413'),
        ((b'Content-Length: 31', b'Transfer-Encoding: chunked'), b'411'),
        ((b'Accept: application/json', b'Accept: ' + b'a' * 1024 * 1024), b'431'),
        ((b'Host: 127.0.0.1:41234', b'Host: a\r\nHost: b'), b'400'),
    ],
    ids=[
        'bad-header',
        'larger-than-the-api-takes',
        'no-length',
        'head-larger-than-1-mib',
        'refused-by-the-http-client',
    ],
)
def test_a_request_it_refuses_is_answered_and_the_run_goes_on(
    tmp_path, serve, caplog, change, status
) -> None:
    # The last is refused on the host: the HTTP client takes no second Host. None of these
    # touches the run's verdict, or a request the agent writes itself could.
    upstream = serve(json_answer())
    with running_relay(upstream.url, tmp_path) as (port, _):
        answer = exchange(port, SENT.replace(*change))
    assert answer.startswith(b'HTTP/1.1 ' + status)
    assert upstream.requests == []
    assert 'refused' in caplog.text or 'cannot send' in caplog.text


def test_a_length_with_more_digits_than_python_reads_is_a_400(
    tmp_path, serve, caplog, digit_limit
) -> None:
    # The sandbox's Python turns no more than 4300 digits into a number; past that the request
    # is malformed, not a handler that dies without an answer or a record.
    upstream = serve(json_answer())
    length = b'Content-Length: ' + b'0' * 5000 + b'31'
    with running_relay(upstream.url, tmp_path) as (port, _):
        answer = exchange(port, SENT.replace(b'Content-Length: 31', length))
        assert _eventually(lambda: 'refused' in caplog.text)
    assert answer.startswith(b'HTTP/1.1 400 Bad Request\r\n')
    assert upstream.requests == []


def test_a_frame_that_lands_in_pieces_is_passed_on_whole(tmp_path, serve) -> None:
    body = b'{"id":"msg_1","content":"' + b'x' * 4000 + b'"}'

    class Slow(Disk):
        def upload(self, content: bytes, path: str) -> None:  # as a provider's upload may
            with open(path, 'wb') as file:
                file.write(content[: len(content) // 2])
                file.flush()
                time.sleep(0.2)
                file.write(content[len(content) // 2 :])

    sandbox = Local()
    sandbox._sandbox = Slow()
    with running_relay(serve(json_answer(body)).url, tmp_path, sandbox) as (port, _):
        answer = exchange(port, SENT)
    assert answer.endswith(b'\r\n\r\n' + body)


def test_a_model_api_it_cannot_reach_is_a_502_for_the_caller_alone(tmp_path, caplog) -> None:
    # The CLI handles a 502 as it would its own failed call; the relay decides nothing.
    with running_relay(unreachable_url(), tmp_path) as (port, _):
        answer = exchange(port, SENT)
    assert answer.startswith(b'HTTP/1.1 502 Bad Gateway\r\n')
    assert 'no answer from the model API' in answer.decode()
    assert 'ConnectError' in caplog.text


def test_a_response_that_breaks_off_breaks_off_for_the_caller(tmp_path, serve, caplog) -> None:
    def respond(handler: socketserver.StreamRequestHandler) -> None:
        handler.wfile.write(b'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n')
        handler.connection.shutdown(socket.SHUT_RDWR)  # gone before the end of the body

    with running_relay(serve(respond).url, tmp_path) as (port, _):
        answer = exchange(port, SENT)
    assert answer.endswith(b'5\r\nhello\r\n')  # no closing chunk: the CLI sees it broke off
    assert 'The model API broke off a response' in caplog.text


@pytest.mark.parametrize(
    ('method', 'target', 'body', 'status'),
    [
        ('POST', '@evil.example/v1/messages', b'', 403),
        ('POST', '/v1/messages/batches', b'{}', 403),
        ('GET', '/v1/messages', b'', 403),
        ('POST', '/v1/messages', b'x' * 101, 413),
    ],
    ids=['path', 'path-prefix', 'method', 'size'],
)
def test_the_host_refuses_what_the_sandbox_side_let_through(
    tmp_path, serve, caplog, monkeypatch, method, target, body, status
) -> None:
    # The host alone decides what leaves it, whatever reached it from the sandbox.
    monkeypatch.setitem(cli_host_login._REQUEST_LIMITS, 'anthropic', 100)
    upstream = serve(json_answer())
    relay = HostRelay('anthropic', upstream.url, {'x-api-key': HOST_KEY}, {}, (), None)
    (tmp_path / 'relay').mkdir()
    head = {'method': method, 'target': target, 'headers': []}
    (tmp_path / 'relay' / '0.taken').write_bytes(json.dumps(head).encode() + b'\n' + body)
    forwarder = Forwarder(relay, Local(), str(tmp_path), {'env': {}})
    forwarder.take(polled(claimed=[['0', 1]]))
    answered = tmp_path / 'relay' / '0.2'  # the head, the body and the end of the answer
    assert _eventually(answered.exists)
    forwarder.close()
    assert upstream.requests == []
    assert b'"status": %d' % status in (tmp_path / 'relay' / '0.0').read_bytes()
    assert status == 413 or f'refused {method} {target}' in caplog.text


def test_closing_stops_a_response_still_on_its_way(tmp_path, serve) -> None:
    def respond(handler: socketserver.StreamRequestHandler) -> None:
        handler.wfile.write(b'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n')
        time.sleep(600)  # a model still thinking

    with running_relay(serve(respond).url, tmp_path) as (port, forwarder):
        with socket.create_connection(('127.0.0.1', port), timeout=60) as cli:
            cli.sendall(SENT)
            answer = b''
            while b'hello' not in answer:
                answer += cli.recv(65536)
            began = time.monotonic()
            forwarder.close()
            assert time.monotonic() - began < 10


def _relay_poll(folder: Path, room: int, budget: int, swept: tuple[str, ...] = ()) -> dict:
    """What the relay's part of a poll of the run in *folder* answers."""
    part = cli_relay._polling(room, budget, list(swept))
    return cli_runtime._poll(_Shell(), str(folder), 0, part)['relay']


def test_a_poll_claims_only_what_the_host_has_room_for(tmp_path) -> None:
    relay = tmp_path / 'relay'
    relay.mkdir()
    for number, size in ((0, 10), (1, 10), (2, 50)):
        (relay / f'{number}.request').write_bytes(b'x' * size)
    (relay / '3.refused').write_text('{"request": "GET / HTTP/1.1"}')
    # Room for one: the next waits, and the run records that one had to.
    found = _relay_poll(tmp_path, 1, 1000)
    assert found['claimed'] == [['0', 10]] and found['full']
    assert found['refused'] == ['{"request": "GET / HTTP/1.1"}']
    # Bytes left for one of 10 but not the 50 after it, which waits and holds back the rest.
    found = _relay_poll(tmp_path, 5, 25)
    assert found['claimed'] == [['1', 10]] and found['full']
    assert sorted(path.name for path in relay.iterdir()) == ['0.taken', '1.taken', '2.request']
    found = _relay_poll(tmp_path, 5, 50)
    assert found['claimed'] == [['2', 50]] and not found['full']


def test_a_poll_names_what_the_sandbox_side_marked_and_sweeps_what_is_done(tmp_path) -> None:
    relay = tmp_path / 'relay'
    relay.mkdir()
    for name in ('4.gone', '4.2', '4.3', '5.failed', '6.0'):
        (relay / name).write_bytes(b'')
    found = _relay_poll(tmp_path, 0, 0)
    assert (found['gone'], found['failed']) == (['4'], ['5'])
    _relay_poll(tmp_path, 0, 0, swept=('4',))  # the frames its CLI left unread go too
    assert sorted(path.name for path in relay.iterdir()) == ['5.failed', '6.0']


def test_a_request_the_agent_holds_open_is_answered_408_and_logged(
    tmp_path, serve, caplog, monkeypatch
) -> None:
    # A CLI sends its whole request at once; one that stops halfway holds no thread for ever.
    monkeypatch.setattr(_cli_relay_worker, 'READ_WAIT_S', 0.5)
    upstream = serve(json_answer())
    with running_relay(upstream.url, tmp_path) as (port, _):
        answer = exchange(port, SENT.split(b'Accept:')[0])  # the head, cut off
        assert _eventually(lambda: 'refused' in caplog.text)
    assert answer.startswith(b'HTTP/1.1 408 Request Timeout\r\n')
    assert upstream.requests == []
