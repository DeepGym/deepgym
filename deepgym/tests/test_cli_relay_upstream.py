"""The host relay's side toward the model API, against stand-in model APIs on this machine: when
it reads the host credential again, and that a response comes back as the model API sent it,
through the network path the host's CLI takes."""

import dataclasses
import gzip
import socketserver
import time
from itertools import count

import httpx
import pytest

from deepgym.cli_host_login import HostRelay
from deepgym.cli_relay_upstream import Upstream, arrived, head_of
from tests.cli_relay_stand_ins import Respond, certificates, json_answer

HEAD = {
    'method': 'POST',
    'target': '/v1/messages',
    'headers': [
        ['Host', '127.0.0.1:1'],
        ['authorization', 'Bearer deepgym-host-relay'],
        ['Content-Length', '2'],
    ],
}


def _login(url: str, token: str = 'login-token-old', **changes: object) -> HostRelay:
    relay = HostRelay('anthropic', url, {'authorization': f'Bearer {token}'}, {}, (), 'a login')
    return dataclasses.replace(relay, **changes)


def _refusing_once() -> Respond:
    """A model API that refuses the first request it gets (401) and answers the rest."""
    calls = count()

    def respond(handler: socketserver.StreamRequestHandler) -> None:
        if next(calls):
            return json_answer()(handler)
        handler.wfile.write(b'HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n')

    return respond


def test_a_refused_login_is_read_again_and_sent_once_more(serve) -> None:
    upstream = serve(_refusing_once())
    fresh = _login(upstream.url, 'login-token-new')
    response = Upstream(_login(upstream.url, reread=lambda: fresh)).send(HEAD, b'{}')
    assert response.status_code == 200
    first, second = upstream.requests
    assert b'Bearer login-token-old' in first
    assert second == first.replace(b'login-token-old', b'login-token-new')


def test_a_login_read_again_unchanged_is_not_sent_again(serve) -> None:
    upstream = serve(_refusing_once())
    relay = _login(upstream.url, reread=lambda: _login(upstream.url))
    assert Upstream(relay).send(HEAD, b'{}').status_code == 401  # as the CLI's own call would
    assert len(upstream.requests) == 1


def test_an_expired_login_is_read_again_once_and_hidden_from_then_on(serve) -> None:
    upstream = serve(json_answer())
    reads = []
    fresh = _login(upstream.url, 'login-token-new', expires=time.time() + 3600)
    relay = _login(upstream.url, expires=time.time() - 1, reread=lambda: reads.append(1) or fresh)
    api = Upstream(relay)
    assert api.send(HEAD, b'{}').status_code == 200
    assert api.send(HEAD, b'{}').status_code == 200
    assert all(b'Bearer login-token-new' in sent for sent in upstream.requests)
    assert len(reads) == 1  # it keeps the new expiry, so the next call does not read it again
    assert 'login-token-new' not in api.redacted(ValueError('refused login-token-new'))
    assert api.secrets == ('login-token-old', 'login-token-new')  # the run redacts both


@pytest.mark.parametrize(
    'again',
    [ValueError("The host's Claude Code login has expired"), {'x-api-key': 'key-of-another-kind'}],
    ids=['cannot-be-read', 'another-kind'],
)
def test_a_credential_that_cannot_take_the_old_ones_place_leaves_it(serve, caplog, again) -> None:
    def reread() -> HostRelay:
        if isinstance(again, Exception):
            raise again
        return dataclasses.replace(_login(upstream.url), headers=again)

    upstream = serve(_refusing_once())
    assert Upstream(_login(upstream.url, reread=reread)).send(HEAD, b'{}').status_code == 401
    assert len(upstream.requests) == 1
    assert 'expired' in caplog.text or 'changed its kind' in caplog.text
    assert 'key-of-another-kind' not in caplog.text


def test_a_model_api_that_pauses_mid_response_is_waited_for(serve) -> None:
    def respond(handler: socketserver.StreamRequestHandler) -> None:
        handler.wfile.write(b'HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhe')
        time.sleep(3)  # a model thinking; no timeout of the relay's own cuts it off
        handler.wfile.write(b'llo')

    response = Upstream(_login(serve(respond).url)).send(HEAD, b'{}')
    assert b''.join(arrived(response)) == b'hello'


def test_a_body_goes_back_as_the_model_api_encoded_it(serve) -> None:
    body = gzip.compress(b'{"id":"msg_1"}')

    def respond(handler: socketserver.StreamRequestHandler) -> None:
        head = b'HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\nContent-Length: %d\r\n\r\n'
        handler.wfile.write(head % len(body) + body)

    response = Upstream(_login(serve(respond).url)).send(HEAD, b'{}')
    assert b''.join(arrived(response)) == body  # its header goes back too: the CLI decodes it


def test_a_redirect_goes_back_to_the_cli_and_is_not_followed(serve) -> None:
    # Followed, it would take the host's key to whatever host it names.
    elsewhere = serve(json_answer())
    location = f'{elsewhere.url}/v1/messages'

    def respond(handler: socketserver.StreamRequestHandler) -> None:
        head = f'HTTP/1.1 307 Temporary Redirect\r\nLocation: {location}\r\nContent-Length: 0'
        handler.wfile.write(head.encode() + b'\r\n\r\n')

    head = head_of(Upstream(_login(serve(respond).url)).send(HEAD, b'{}'))
    assert (head['status'], ['Location', location] in head['headers']) == (307, True)
    assert elsewhere.requests == []


def test_a_request_goes_through_the_proxy_the_host_cli_uses(serve) -> None:
    proxy = serve(json_answer())
    relay = _login('http://api.example', proxy=proxy.url)  # a name only the proxy resolves
    assert Upstream(relay).send(HEAD, b'{}').status_code == 200
    (sent,) = proxy.requests
    assert sent.startswith(b'POST http://api.example/v1/messages HTTP/1.1\r\n')


def test_a_tls_proxy_certificate_the_host_adds_is_trusted(serve, tmp_path) -> None:
    authority, certificate, key = certificates(tmp_path)
    upstream = serve(json_answer(), tls=(certificate, key))
    trusted = _login(upstream.url, trust=(str(authority),))
    assert Upstream(trusted).send(HEAD, b'{}').status_code == 200
    with pytest.raises(httpx.ConnectError, match='CERTIFICATE_VERIFY_FAILED'):
        Upstream(_login(upstream.url)).send(HEAD, b'{}')
