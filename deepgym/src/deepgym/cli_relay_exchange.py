"""One relayed request's way through the host (see :mod:`deepgym.cli_relay`): read out of the
sandbox, sent upstream signed with the host's credential (:mod:`deepgym.cli_relay_upstream`),
and its response written back in numbered frames as it arrives, for the sandbox side
(``_cli_relay_worker.py``) to pass on to the CLI."""

from __future__ import annotations

import base64
import json
import logging
import shlex
import socket
import threading
from collections.abc import Callable
from http import HTTPStatus
from typing import TYPE_CHECKING, TypeVar

import httpx

from deepgym._cli_relay_worker import DATA, END, FAILED, HEAD, error_body
from deepgym.cli_host_login import HostRelay
from deepgym.cli_relay_policy import offline_refusal
from deepgym.cli_relay_retry import again
from deepgym.cli_relay_upstream import BrokeOffError, Upstream, arrived, head_of, shut
from deepgym.exceptions import SandboxError

if TYPE_CHECKING:
    from deepgym.session import SandboxBackend

logger = logging.getLogger(__name__)
# Reading one request out of the sandbox: one at the model API's size limit over a slow link
# takes minutes, far longer than a CLI waits for an answer.
_READ_TIMEOUT_S = 3600
# Reads one claimed request out of the sandbox. It leaves the file, so it can run twice: the
# host's next poll deletes it (see deepgym.cli_relay).
_READ = (
    'import base64, sys; data = open(sys.argv[1], "rb").read(); '
    'sys.stdout.write(base64.b64encode(data).decode())'
)

_T = TypeVar('_T')


class _StoppedError(Exception):
    """The run ended, or the CLI hung up, while the request was on its way: nothing more goes
    to the sandbox for it."""


class Exchange:
    """One request a poll claimed, on its way through the host.

    Args:
        number: Its number in the run's relay folder.
        size: Its size in bytes, as the sandbox holds it.
        backend: The run's sandbox, which the request is read from and frames written to.
        directory: The run's root-only staging folder.
        relay: What the host forwards: the model API's paths and size limit.
        api: The model API, as the host's CLI calls it.
        ending: Set once the run ends.
    """

    def __init__(
        self,
        number: str,
        size: int,
        backend: SandboxBackend,
        directory: str,
        relay: HostRelay,
        api: Upstream,
        ending: threading.Event,
    ) -> None:
        self.number, self.size = number, size
        self.gone = False
        """Whether the CLI hung up: then the response stops, and what it left is swept."""
        self._backend, self._directory, self._relay, self._api = backend, directory, relay, api
        self._ending = ending
        self._frames = 0
        self._connection: socket.socket | None = None
        self._lock = threading.Lock()
        self.at_rest = threading.Event()
        """Set while no call for this request is on its way to the sandbox; once the request is
        stopped, none follows."""
        self.at_rest.set()

    def run(self, read: Callable[[], None]) -> None:
        """Take the request from the sandbox to the model API and its response back, calling
        *read* once the host holds the request: its file in the sandbox can go then.

        Raises:
            Exception: Whatever failed on the sandbox's side (reading the request, writing a
                frame). The model API's failures are the CLI's to handle (see the module
                docstring of :mod:`deepgym.cli_relay`), and a request stopped is no failure.
        """
        try:
            self._relay_one(read)
        except _StoppedError:
            pass
        finally:
            self._hang_up()

    def stop(self) -> None:
        """Hang up on the model API, whatever the request is at: the run is ending, or (with
        :attr:`gone` set first) its CLI hung up. What is still connecting is hung up on as soon
        as it is through (:meth:`_connected`)."""
        with self._lock:
            if self._connection is not None:
                shut(self._connection)

    def _connected(self, sock: socket.socket) -> None:
        """Keep a handle of our own on a connection to the model API, for :meth:`stop` at any time
        from here on: the client wraps *sock* in TLS, and closes it, when it likes.

        Raises:
            _StoppedError: Once the request is stopped, so that nothing is sent.
        """
        self._hang_up()  # the one before, if a login was refused there
        with self._lock:
            if self._stopped():
                raise _StoppedError
            self._connection = sock.dup()

    def _hang_up(self) -> None:
        with self._lock:
            connection, self._connection = self._connection, None
        if connection is not None:
            shut(connection)
            connection.close()

    def _relay_one(self, read: Callable[[], None]) -> None:
        request = self._read()
        read()
        line, _, body = request.partition(b'\n')
        head = json.loads(line)
        # Checked again here, whatever the sandbox side let through: the host alone decides
        # what leaves it, and its base URL plus one of these paths can reach nothing else.
        if head['method'] != 'POST' or head['target'].partition('?')[0] not in self._relay.paths:
            logger.warning('The relay refused %s %s', head['method'], head['target'])
            return self._answer(403, 'The DeepGym relay forwards only the model API calls')
        if len(body) > self._relay.limit:
            return self._answer(413, 'Request larger than the model API takes')
        if not self._backend.cli_internet:
            refusal = offline_refusal(body, web_search=self._backend.cli_web_search)
            if refusal:
                return self._answer(403, refusal)
        response = self._sent(head, body)
        if response is None:
            return None
        try:
            self._send(HEAD, json.dumps(head_of(response)).encode())
            try:
                for data in arrived(response):
                    self._send(DATA, data)
            except BrokeOffError as exc:
                if self._stopped():
                    raise _StoppedError from None
                logger.warning('The model API broke off a response: %s', self._api.redacted(exc))
                return self._send(FAILED)
            return self._send(END)
        finally:
            response.close()

    def _sent(self, head: dict, body: bytes) -> httpx.Response | None:
        """Send the request upstream and return the response as it begins; None once the CLI
        has been answered here instead."""
        try:
            response = self._api.send(head, body, self._connected)
        except (httpx.LocalProtocolError, httpx.InvalidURL) as exc:
            # The request itself is at fault. The error can quote a header, so it is logged
            # redacted and never sent back.
            logger.warning('The relay cannot send a request: %s', self._api.redacted(exc))
            self._answer(400, 'The DeepGym relay cannot send this request')
            return None
        except Exception as exc:
            # Whatever it was, no answer came: a SOCKS proxy's library has errors of its own, which
            # are none of httpx's, and a host can be out of file descriptors.
            if self._stopped():  # it was the relay that hung up
                raise _StoppedError from None
            logger.warning(
                'The relay got no answer from the model API: %s', self._api.redacted(exc)
            )
            self._answer(502, 'The DeepGym relay got no answer from the model API')
            return None
        return response

    def _stopped(self) -> bool:
        return self.gone or self._ending.is_set()

    def _send(self, kind: bytes, payload: bytes = b'') -> None:
        """Write one frame of the response for the sandbox side to pass on; one whose upload
        the sandbox provider lost is written again at its place."""
        frame = kind + len(payload).to_bytes(8, 'big') + payload
        path = f'{self._directory}/relay/{self.number}.{self._frames}'
        self._again(f'frame {self._frames}', lambda: self._backend._sandbox.upload(frame, path))
        self._frames += 1  # only once it landed: a frame that failed keeps its place

    def _again(self, what: str, call: Callable[[], _T]) -> _T:
        """Return what *call*, the sandbox call named *what*, returns, sent again while the
        sandbox provider loses it (see :func:`~deepgym.cli_relay_retry.again`).

        Raises:
            _StoppedError: Once the request is stopped: nothing more is sent, and a send that
                failed then is no failure.
        """

        def send() -> _T:
            self.at_rest.clear()  # before it looks whether to go on: whoever stops it waits then
            try:
                if self._stopped():
                    raise _StoppedError
                return call()
            except Exception:
                if self._stopped():
                    raise _StoppedError from None
                raise
            finally:
                self.at_rest.set()

        return again(f'{what} of request {self.number}', send, self._api.redacted)

    def _answer(self, status: int, message: str) -> None:
        """Answer the request with *status* and an error body, as the sandbox side answers."""
        body = error_body(message)
        headers = [['Content-Type', 'application/json'], ['Content-Length', str(len(body))]]
        head = {'status': status, 'reason': HTTPStatus(status).phrase, 'headers': headers}
        self._send(HEAD, json.dumps(head).encode())
        self._send(DATA, body)
        self._send(END)

    def _read(self) -> bytes:
        """The request the poll claimed, read out of the sandbox, which keeps it until the
        host's next poll (see :meth:`run`)."""
        path = shlex.quote(f'{self._directory}/relay/{self.number}.taken')
        command = f'python3 -I -c {shlex.quote(_READ)} {path}'
        read = self._again('the read', lambda: self._backend.exec_trusted(command, _READ_TIMEOUT_S))
        if read.exit_code:
            raise SandboxError(f'Could not read a relayed request: {read.output}')
        return base64.b64decode(read.output)
