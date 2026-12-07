"""Forward a CLI agent's model calls from its sandbox to the host's model provider.

A run with a :class:`~deepgym.cli_host_login.HostRelay` puts no model credential in the
sandbox. The CLI calls a loopback endpoint there, whose handler (``_cli_relay_worker.py``) files
each request in the run's root-only staging folder. The host's polls of the run
(:func:`deepgym.cli_runtime.execute_cli`) carry the relay's part, which claims waiting requests,
as many as the host has room for. Each one then goes its own way
(:mod:`deepgym.cli_relay_exchange`): read out of the sandbox, sent upstream signed with the
host's credential, its response written back as it arrives. So the host starts every exchange
and the sandbox never dials out: it works behind NAT, with the same calls on every provider.

A relayed request never decides a run's verdict by itself: the agent can send requests of its own
to the same endpoint. One the host cannot get to the model API is answered ``502``, and a response
the model API breaks off breaks off for the CLI too; the CLI handles either as it would its own
failed call, and the rules that read its events decide. A failure on the relay's side of the
sandbox (a request that cannot be read or held, a frame that cannot be written) ends the run with
:class:`~deepgym.exceptions.SandboxError` from that failure: no verdict when the sandbox provider's
transport failed (see :func:`~deepgym.exceptions.is_infrastructure_failure`), else the agent's
judged 0, since its own processes (a full disk, say) may be why. The one exception is a request
the sandbox cannot hold before any model call went out, on the policy's first action in a fresh
session: nothing the policy did can be why, so that is no verdict, as a supervisor that cannot
start its CLI then is (:func:`deepgym.cli_runtime.execute_cli`).
"""

from __future__ import annotations

import json
import logging
import shlex
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel

from deepgym.cli_host_login import HostRelay
from deepgym.cli_relay_exchange import Exchange
from deepgym.cli_relay_upstream import Upstream
from deepgym.exceptions import SandboxError, SandboxUnreachableError
from deepgym.redaction import redactor

if TYPE_CHECKING:
    from deepgym.session import SandboxBackend

logger = logging.getLogger(__name__)
RELAY_WORKER = Path(__file__).with_name('_cli_relay_worker.py')
"""The sandbox side of the relay, staged beside the CLI supervisor as relay.py."""

MAX_IN_FLIGHT = 64
"""Requests forwarded at once. Each agent a CLI runs, its subagents included, has one model call
in flight at a time, with a token count or a small side call now and then, so a CLI does not come
near this. It bounds the host's threads and connections for an agent that floods its own
endpoint. Past it requests wait in the sandbox, and the run records that it was full."""
# How long closing waits for a forward still writing to the sandbox. A write takes about a
# second; past this the run's teardown goes on and the late write is logged.
_CLOSE_WAIT_S = 30
# The relay's part of a poll, run in the sandbox (see Forwarder.part). It deletes what is left of
# the requests the host is done with, claims waiting requests in order while the host has room
# for their number and bytes, and passes up to 64 KiB of refusal records (the rest on later
# polls). It names the requests whose CLI hung up (.gone) and those the sandbox could not hold
# (.failed), and whether a request had to wait for room.
_PART = """
import json, sys
from pathlib import Path


def _relay_poll(folder, room, budget, swept):
    answer = {'claimed': [], 'refused': [], 'gone': [], 'failed': [], 'full': False}
    if not folder.is_dir():
        return answer
    number = lambda path: path.name.split('.')[0]
    in_order = lambda pattern: sorted(folder.glob(pattern), key=lambda path: int(number(path)))
    for path in folder.iterdir():
        if number(path) in swept:
            path.unlink(missing_ok=True)
    size = 0
    for path in in_order('*.request'):
        length = path.stat().st_size
        if len(answer['claimed']) == room or size + length > budget:
            answer['full'] = True
            break
        path.rename(path.with_suffix('.taken'))
        answer['claimed'].append([number(path), length])
        size += length
    spent = 0
    for path in in_order('*.refused'):
        record = path.read_text()
        if answer['refused'] and spent + len(record) > 65536:
            break
        answer['refused'].append(record)
        spent += len(record)
        path.unlink()
    answer['gone'] = [number(path) for path in folder.glob('*.gone')]
    answer['failed'] = [number(path) for path in folder.glob('*.failed')]
    return answer
"""


class _Answer(BaseModel):
    """What the relay's part of a poll prints (:data:`_PART`), for :meth:`Forwarder.take`."""

    claimed: list[tuple[str, int]]
    refused: list[str]
    gone: list[str]
    failed: list[str]
    full: bool


def read_answer(line: str) -> dict:
    """Read the line the relay's part of a poll printed (see :meth:`Forwarder.part`).

    Raises:
        ValueError: If it is not of that part's shape.
    """
    return _Answer.model_validate_json(line).model_dump(mode='json')


def check_relayed(relay: HostRelay, provider: str, argv: tuple[str, ...]) -> None:
    """Refuse *relay* for a CLI of another *provider*, or where a host credential would reach
    the sandbox: in what the relay hands the CLI (its environment and options) or in *argv*.

    Raises:
        ValueError: If so; the message never quotes the credential.
    """
    if relay.provider != provider:
        raise ValueError(f'The host relay is not for the {provider} CLI')
    redact = redactor(list(relay.secrets), detect=False)
    handed = [*relay.env.values(), *relay.args]
    if redact(handed) != handed:
        raise ValueError('The host relay would put a host credential in the sandbox')
    if redact(list(argv)) != list(argv):
        raise ValueError('CLI argv cannot contain the host credential')


class Forwarder:
    """Forward one run's model calls, each in its own thread, until :meth:`close`.

    Making one stages the sandbox side of the relay for the run: its handler goes beside the
    supervisor, and *config*, the supervisor's request, gets what the handler lets through and
    what the CLI's environment gets (:attr:`HostRelay.env`).

    Args:
        relay: The host's endpoint, credential and network settings, and what it forwards.
        backend: The run's sandbox, which requests are read from and responses written to.
        directory: The run's root-only staging folder.
        config: The supervisor's request, not yet uploaded.
        first_action: Whether the run is the policy's first action in a fresh session.
    """

    def __init__(
        self,
        relay: HostRelay,
        backend: SandboxBackend,
        directory: str,
        config: dict,
        *,
        first_action: bool = False,
    ) -> None:
        backend._sandbox.upload(RELAY_WORKER.read_bytes(), f'{directory}/relay.py')
        config['relay'] = {'paths': relay.paths, 'limit': relay.limit}
        config['env'] |= relay.env
        self._relay = relay
        self._backend = backend
        self._directory = directory
        self._api = Upstream(relay)
        self._lock = threading.Lock()
        self._ending = threading.Event()
        self._exchanges: dict[str, Exchange] = {}
        self._threads: list[threading.Thread] = []
        self._sweep: set[str] = set()
        self._failure: BaseException | None = None
        self._first_action = first_action
        self._claimed = False
        self.full = False
        """Whether a request had to wait for room (:data:`MAX_IN_FLIGHT`, or the bytes in
        flight) at some point of the run."""

    @property
    def secrets(self) -> tuple[str, ...]:
        """The host credentials the run's output is redacted for: the relay's, and each one
        read again since (:attr:`.Upstream.secrets`)."""
        return self._api.secrets

    def room(self) -> tuple[int, int]:
        """How many more requests, and how many bytes of them, the next poll may claim.

        Requests in flight hold at most twice the largest the model API takes, so one at that
        limit always fits once the others are done."""
        with self._lock:
            held = sum(exchange.size for exchange in self._exchanges.values())
            return MAX_IN_FLIGHT - len(self._exchanges), 2 * self._relay.limit - held

    def part(self) -> str:
        """The relay's part of the run's next poll: Python that runs after the poll in the same
        process, on the run's folder (its first argument), and prints one more line of JSON,
        for :meth:`take`."""
        room, budget = self.room()
        with self._lock:
            swept, self._sweep = sorted(self._sweep), set()
        return _polling(room, budget, swept)

    def take(self, answer: dict) -> None:
        """Start forwarding each request the poll claimed, log each one the sandbox refused,
        and stop each response whose CLI hung up.

        Raises:
            SandboxError: If the relay's side of the sandbox failed, which ends the run (see
                the module's docstring), from that failure.
        """
        for record in answer['refused']:
            logger.warning('The relay refused a request: %s', record)
        if answer['full'] and not self.full:
            logger.warning('The relay has %d requests in flight; others wait', MAX_IN_FLIGHT)
        self.full = self.full or answer['full']
        with self._lock:
            if answer['failed'] and self._failure is None:
                # Before any model call went out on the policy's first action, nothing the
                # policy did can have filled the sandbox: no verdict.
                first = self._first_action and not self._claimed
                self._failure = (SandboxUnreachableError if first else SandboxError)(
                    'The sandbox could not hold a model call its CLI made: its disk may be full'
                )
                logger.warning('The relay failed on its side of the sandbox: %s', self._failure)
            for number in answer['gone']:
                if (exchange := self._exchanges.get(number)) is None:
                    self._sweep.add(number)  # it had ended: what it left goes on the next poll
                else:
                    exchange.gone = True
                    exchange.stop()
            for number, size in answer['claimed']:
                exchange = Exchange(
                    number,
                    size,
                    self._backend,
                    self._directory,
                    self._relay,
                    self._api,
                    self._ending,
                )
                self._exchanges[number] = exchange
                self._claimed = True
                thread = threading.Thread(target=self._forward, args=(exchange,), daemon=True)
                self._threads = [*filter(threading.Thread.is_alive, self._threads), thread]
                thread.start()
            failure = self._failure
        if failure is not None:
            raise SandboxError(
                f'The host relay failed on its side of the sandbox: {self._api.redacted(failure)}'
            ) from failure

    def close(self) -> None:
        """Stop every response on its way, wait for the forwards to finish writing, and log the
        refusals the run's last moments left. Never raises: the run keeps its own ending."""
        self._ending.set()
        with self._lock:
            for exchange in self._exchanges.values():
                exchange.stop()
            threads = list(self._threads)
        deadline = time.monotonic() + _CLOSE_WAIT_S
        for thread in threads:
            thread.join(max(0, deadline - time.monotonic()))
            if thread.is_alive():
                logger.warning('A relayed response was still being written after the run')
        if self._failure is None:
            command = f'python3 -I -c {shlex.quote(_polling(0, 0, []))} {self._directory}'
            try:
                done = self._backend.exec_trusted(command, 30)
                for record in json.loads(done.output)['refused'] if not done.exit_code else ():
                    logger.warning('The relay refused a request: %s', record)
            except Exception as exc:  # the run is over; the log lines were all this was for
                logger.warning('The relay could not read its last refusals: %s', type(exc).__name__)
        self._api.client.close()

    def _forward(self, exchange: Exchange) -> None:
        try:
            exchange.run()
        except Exception as exc:  # on the sandbox's side: the run ends at its next poll
            logger.warning(
                'The relay failed on its side of the sandbox: %s', self._api.redacted(exc)
            )
            with self._lock:
                self._failure = self._failure or exc
        finally:
            with self._lock:
                del self._exchanges[exchange.number]
                if exchange.gone:
                    self._sweep.add(exchange.number)


def _polling(room: int, budget: int, swept: list[str]) -> str:
    """The relay's part of a poll, for *room* more requests of *budget* bytes, deleting what is
    left of the requests numbered *swept*."""
    call = f"_relay_poll(Path(sys.argv[1]) / 'relay', {room}, {budget}, {swept!r})"
    return f'{_PART}\nprint(json.dumps({call}))\n'
