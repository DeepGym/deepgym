"""One relayed request's way through the host (see :mod:`deepgym.cli_relay`): read out of the
sandbox, sent upstream signed with the host's credential (:mod:`deepgym.cli_relay_upstream`),
and its response written back in numbered frames as it arrives, for the sandbox side
(``_cli_relay_worker.py``) to pass on to the CLI."""

from __future__ import annotations

import base64
import json
import logging
import shlex
import threading
import time
from http import HTTPStatus
from typing import TYPE_CHECKING

import httpx

from deepgym._cli_relay_worker import DATA, END, FAILED, HEAD, error_body
from deepgym.cli_host_login import HostRelay
from deepgym.cli_relay_policy import offline_refusal
from deepgym.cli_relay_upstream import BrokeOffError, Upstream, arrived, head_of, shut
from deepgym.exceptions import SandboxError, is_infrastructure_failure

if TYPE_CHECKING:
    from deepgym.session import SandboxBackend

logger = logging.getLogger(__name__)
# Reading one request out of the sandbox: one at the model API's size limit over a slow link
# takes minutes, far longer than a CLI waits for an answer.
_READ_TIMEOUT_S = 3600
# A sandbox provider's file call fails in transport now and then (E2B's did once in a live run,
# 2026-12-05). A frame whose upload failed so is sent again at its own place after each of these
# waits, about 8 s in all; past them the run ends, with no verdict (see deepgym.cli_relay).
_RESEND_WAITS_S = (0.5, 1, 2, 4)
# Reads one claimed request out of the sandbox and deletes it.
_READ = (
    'import base64, os, sys; path = sys.argv[1]; data = open(path, "rb").read(); '
    'os.unlink(path); sys.stdout.write(base64.b64encode(data).decode())'
)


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
        self._response: httpx.Response | None = None
        self._lock = threading.Lock()

    def run(self) -> None:
        """Take the request from the sandbox to the model API and its response back.

        Raises:
            Exception: Whatever failed on the sandbox's side (reading the request, writing a
                frame). The model API's failures are the CLI's to handle (see the module
                docstring of :mod:`deepgym.cli_relay`), and a request stopped is no failure.
        """
        try:
            self._relay_one()
        except _StoppedError:
            pass

    def stop(self) -> None:
        """Stop the response on its way: the run is ending, or (with :attr:`gone` set first)
        its CLI hung up."""
        with self._lock:
            if self._response is not None:
                shut(self._response)

    def _relay_one(self) -> None:
        line, _, body = self._read().partition(b'\n')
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
            with self._lock:
                self._response = None
            shut(response)
            response.close()

    def _sent(self, head: dict, body: bytes) -> httpx.Response | None:
        """Send the request upstream and return the response as it begins; None once the CLI
        has been answered here instead."""
        try:
            response = self._api.send(head, body)
        except (httpx.LocalProtocolError, httpx.InvalidURL) as exc:
            # The request itself is at fault. The error can quote a header, so it is logged
            # redacted and never sent back.
            logger.warning('The relay cannot send a request: %s', self._api.redacted(exc))
            self._answer(400, 'The DeepGym relay cannot send this request')
            return None
        except httpx.TransportError as exc:
            logger.warning(
                'The relay got no answer from the model API: %s', self._api.redacted(exc)
            )
            self._answer(502, 'The DeepGym relay got no answer from the model API')
            return None
        with self._lock:
            stopped = self._stopped()
            self._response = None if stopped else response
        if stopped:  # the CLI hung up, or the run ended, while the model API was answering
            response.close()
            raise _StoppedError
        return response

    def _stopped(self) -> bool:
        return self.gone or self._ending.is_set()

    def _send(self, kind: bytes, payload: bytes = b'') -> None:
        """Write one frame of the response for the sandbox side to pass on."""
        if self._stopped():
            raise _StoppedError
        frame = kind + len(payload).to_bytes(8, 'big') + payload
        path = f'{self._directory}/relay/{self.number}.{self._frames}'
        for wait in (*_RESEND_WAITS_S, None):
            try:
                self._backend._sandbox.upload(frame, path)
                break
            except Exception as exc:  # sent again at its place only when the transport failed
                if self._stopped():
                    raise _StoppedError from None
                if not is_infrastructure_failure(exc):
                    raise
                if wait is None:  # the bound ran out: the run records it, with the cause
                    raise SandboxError(
                        f'A response frame did not land after {len(_RESEND_WAITS_S)} resends '
                        f'in {sum(_RESEND_WAITS_S):g} s: {self._api.redacted(exc)}'
                    ) from exc
                logger.warning('The relay sends a frame again: %s', self._api.redacted(exc))
                time.sleep(wait)
        self._frames += 1  # only once it landed: a frame that failed keeps its place

    def _answer(self, status: int, message: str) -> None:
        """Answer the request with *status* and an error body, as the sandbox side answers."""
        body = error_body(message)
        headers = [['Content-Type', 'application/json'], ['Content-Length', str(len(body))]]
        head = {'status': status, 'reason': HTTPStatus(status).phrase, 'headers': headers}
        self._send(HEAD, json.dumps(head).encode())
        self._send(DATA, body)
        self._send(END)

    def _read(self) -> bytes:
        """The request the poll claimed: read out of the sandbox, which no longer holds it."""
        path = shlex.quote(f'{self._directory}/relay/{self.number}.taken')
        read = self._backend.exec_trusted(
            f'python3 -I -c {shlex.quote(_READ)} {path}', _READ_TIMEOUT_S
        )
        if read.exit_code:
            raise SandboxError(f'Could not read a relayed request: {read.output}')
        return base64.b64decode(read.output)
