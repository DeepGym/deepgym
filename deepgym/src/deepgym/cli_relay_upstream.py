"""The host relay's side toward the model API (see :mod:`deepgym.cli_relay`).

Its client goes where the host's CLI goes, through the same proxy and trusting the same
certificate files, with no timeout of its own. Each request goes as the CLI sent it, but for
the host's credential in place of the dummy's and the hop headers. A stored login is read again
once it expires, and after the model API refuses a request (401) it goes once more with the
credential read again, as the CLIs do with their own.
"""

from __future__ import annotations

import contextlib
import logging
import queue
import socket
import ssl
import threading
import time
from collections.abc import Iterator, Mapping
from functools import partial

import httpx

from deepgym.cli_host_login import HostRelay, trusted_context
from deepgym.redaction import redact_text

logger = logging.getLogger(__name__)
_DROPPED = frozenset({'connection', 'transfer-encoding'})
# Response headers about the connection to the host, not about the response: the handler
# frames the body for the CLI itself.
_RESPONSE_HOP = frozenset({'connection', 'keep-alive', 'proxy-connection', 'transfer-encoding'})


class BrokeOffError(Exception):
    """The model API's response broke off before its end."""


class _OwnConnection(httpx.BaseTransport):
    """Send each request on a connection of its own. One that requests share is the next one's as
    soon as a response has arrived, while :func:`shut` may still end it for the one before."""

    def __init__(self, verify: ssl.SSLContext, proxy: httpx.Proxy | None) -> None:
        # The limit closes each with its response. One pool with it for all requests would not
        # do: that still passes some connections on, and closes some it has just passed on.
        limits = httpx.Limits(max_keepalive_connections=0)
        self._new = partial(httpx.HTTPTransport, verify=verify, proxy=proxy, limits=limits)
        self._new()  # refuses a proxy it can't use now, as the run starts
        self._unanswered: set[httpx.HTTPTransport] = set()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        own = self._new()
        self._unanswered.add(own)
        try:
            return own.handle_request(request)
        finally:
            self._unanswered.discard(own)

    def close(self) -> None:
        """Hang up on the model API for each request it has not begun to answer."""
        for own in tuple(self._unanswered):
            own.close()


class Upstream:
    """Send relayed requests to the model API the host's CLI calls, signed as it signs them.

    Args:
        relay: The host's endpoint, credential and network settings.
    """

    def __init__(self, relay: HostRelay) -> None:
        self._relay = relay
        self._host = httpx.URL(relay.upstream).netloc.decode('ascii')
        self._headers: Mapping[str, str] = relay.headers
        self._expires = relay.expires
        self.secrets = relay.secrets
        """The host credentials this relay signed with: the relay's, then each one read again."""
        self._rereading = threading.Lock()
        proxy = httpx.Proxy(relay.proxy) if relay.proxy else None
        transport = _OwnConnection(trusted_context(relay.trust), proxy)
        self.client = httpx.Client(transport=transport, timeout=None, trust_env=False)

    def send(self, head: dict, body: bytes) -> httpx.Response:
        """Send the request the CLI made (*head*, *body*) and return the response as it begins.

        Raises:
            httpx.LocalProtocolError: If the request cannot be sent as it is; so does
                httpx.InvalidURL.
            httpx.TransportError: If the model API gave no answer.
        """
        signed = self._signed()
        response = self.client.send(self._request(head, body, signed), stream=True)
        if response.status_code == 401 and (again := self._signed(refused=signed)) != signed:
            response.close()  # read again since it was sent: once more, as a CLI retries
            response = self.client.send(self._request(head, body, again), stream=True)
        return response

    def redacted(self, exc: BaseException) -> str:
        """*exc* as a log line, with every host credential this run used hidden."""
        return redact_text(f'{type(exc).__name__}: {exc}', self.secrets)

    def _signed(self, refused: Mapping[str, str] | None = None) -> Mapping[str, str]:
        """The auth headers to send: read again once the stored login has expired, or after the
        model API refused *refused* and no other request read them again since."""
        with self._rereading:
            if refused is None and (self._expires is None or time.time() < self._expires):
                return self._headers
            if (refused is not None and refused != self._headers) or self._relay.reread is None:
                return self._headers
            try:
                fresh = self._relay.reread()
            except (OSError, ValueError) as exc:  # its messages never quote a credential
                logger.warning('The relay could not read the host credential again: %s', exc)
                return self._headers
            if set(fresh.headers) != set(self._headers) or fresh.upstream != self._relay.upstream:
                logger.warning('The host credential changed its kind or endpoint; kept the old one')
                return self._headers
            if fresh.headers != self._headers:
                self.secrets = (*self.secrets, *fresh.secrets)
                self._headers = fresh.headers
            self._expires = fresh.expires
            return self._headers

    def _request(self, head: dict, body: bytes, signed: Mapping[str, str]) -> httpx.Request:
        """The upstream request: the CLI's, with the host's credential and upstream host."""
        headers = []
        for name, value in head['headers']:
            lowered = name.lower()
            if lowered in _DROPPED:
                continue
            if lowered == 'host':
                value = self._host
            elif lowered == 'content-length':
                value = str(len(body))
            elif lowered in signed:
                value = signed[lowered]
            headers.append((name.encode('latin-1'), value.encode('latin-1')))
        url = self._relay.upstream + head['target']
        return httpx.Request(head['method'], url, headers=headers, content=body)


def head_of(response: httpx.Response) -> dict:
    """*response*'s status line and headers, less those about the connection to the host."""
    headers = [
        [name.decode('latin-1'), value.decode('latin-1')]
        for name, value in response.headers.raw
        if name.decode('latin-1').lower() not in _RESPONSE_HOP
    ]
    return {'status': response.status_code, 'reason': response.reason_phrase, 'headers': headers}


def arrived(response: httpx.Response) -> Iterator[bytes]:
    """Yield *response*'s body as it arrives, each time all that came in while the last piece
    was being written: a stream of small events is never held back, nor slowed to one write
    per event.

    Raises:
        BrokeOffError: If the body stops before its end, from what stopped it.
    """
    pieces: queue.SimpleQueue[bytes | BaseException | None] = queue.SimpleQueue()

    def read() -> None:
        try:
            for piece in response.iter_raw():
                pieces.put(piece)
            pieces.put(None)
        except BaseException as exc:  # handed to the writer, which raises it
            pieces.put(exc)

    threading.Thread(target=read, daemon=True).start()
    while True:
        batch = [pieces.get()]
        while isinstance(batch[-1], bytes) and not pieces.empty():
            batch.append(pieces.get())
        if data := b''.join(piece for piece in batch if isinstance(piece, bytes)):
            yield data
        if isinstance(batch[-1], BaseException):
            raise BrokeOffError(f'{type(batch[-1]).__name__}: {batch[-1]}') from batch[-1]
        if batch[-1] is None:
            return


def shut(response: httpx.Response) -> None:
    """Wake a thread reading *response*: closing a socket another thread reads does not."""
    stream = response.extensions.get('network_stream')
    sock = stream.get_extra_info('socket') if stream is not None else None
    if sock is not None:
        with contextlib.suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)
