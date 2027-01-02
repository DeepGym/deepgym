"""Serve a CLI agent's model calls in the sandbox by handing each one to the host.

The CLI supervisor (``_cli_worker.py``) loads this file from its staging folder for a run whose
model credential stays on the host (see :mod:`deepgym.cli_relay`). Each connection the CLI opens
to its loopback endpoint reaches the handler below through the supervisor's socket. The handler
reads one request and refuses all but the model API calls the host allowed. It writes an allowed
request to a file in the root-only relay folder, where a poll of the host's claims it. The host
sends it upstream with its own credential and writes the response back in numbered frames, which
the handler passes on to the CLI as each one lands. A CLI that hangs up leaves a ``.gone`` file,
and the host stops that response; a request the sandbox cannot hold leaves a ``.failed`` file,
and the host ends the run. Standard library only.
"""

from __future__ import annotations

import contextlib
import errno
import json
import os
import re
import select
import socket
import socketserver
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from http import HTTPStatus
from itertools import count
from pathlib import Path
from typing import BinaryIO

RELAY_PORT = '@DEEPGYM_RELAY_PORT@'
"""Where a host relay run's environment and options name the port of the CLI's endpoint.
The supervisor puts the port its bridge bound there, so no process can hold the port first."""
# A request head larger than this is refused (431). Far above what a CLI or an HTTP server
# takes, it keeps a request the agent writes itself from growing a root process here.
HEAD_LIMIT = 1024 * 1024
# How long each read of a request may wait for the next bytes, as the CONNECT proxy's does: a
# CLI sends its whole request at once, so only a request the agent holds open waits this long.
READ_WAIT_S = 15
# How much of a refused request's first line its record for the host keeps; the record also
# gives the line's whole length. A CLI's request line is far shorter.
SHOWN = 200
# The frames the host writes for a response (deepgym.cli_relay): its head, body bytes, its end,
# and a failure on the way. Each is a file: the kind, the payload's length in 8 bytes, the payload.
HEAD, DATA, END, FAILED = b'H', b'D', b'E', b'X'
# Where a container finds the limit on its memory, by the version of its cgroups.
MEMORY_LIMITS = ('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory/memory.limit_in_bytes')
_ONE_AT_A_TIME = threading.Lock()
_TOKEN = re.compile(rb"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
_VALUE = re.compile(rb'[\t\x20-\x7e\x80-\xff]*')
_TARGET = re.compile(rb'/[\x21-\x7e]*')


class RefusedError(Exception):
    """A request the relay answers itself, with *status*, and logs for the host."""

    def __init__(self, status: int, reason: str) -> None:
        super().__init__(reason)
        self.status = status


def error_body(message: str) -> bytes:
    """The body of every answer the relay gives itself, on either side of it."""
    return json.dumps({'type': 'error', 'error': {'type': 'relay', 'message': message}}).encode()


def with_port(config: dict, port: str) -> tuple[list[str], dict[str, str]]:
    """The CLI's command line and environment once its endpoint listens on *port*:
    :data:`RELAY_PORT` becomes it in the environment and in the options before ``--``, never
    in the task after it."""
    argv = list(config['argv'])
    end = argv.index('--') if '--' in argv else len(argv)
    argv[:end] = [arg.replace(RELAY_PORT, port) for arg in argv[:end]]
    return argv, {name: value.replace(RELAY_PORT, port) for name, value in config['env'].items()}


def handler(directory: Path, relay: dict) -> type[socketserver.StreamRequestHandler]:
    """Return the handler for one CLI connection: one request, then the connection closes.

    Args:
        directory: The run's root-only staging folder; requests and frames go in its relay folder.
        relay: What the host forwards: ``paths``, the request paths (no query) any POST must
            have, and ``limit``, the largest request body the model API documents (413 above).
    """
    folder = directory / 'relay'
    folder.mkdir(mode=0o700, exist_ok=True)
    paths, limit = frozenset(relay['paths']), relay['limit']
    _hold_in_memory(folder, limit)
    numbers = count()

    class Relay(socketserver.StreamRequestHandler):
        timeout = READ_WAIT_S  # while the request is read; the response has no limit of ours

        def handle(self) -> None:
            number = next(numbers)
            try:
                if not self._take(number):
                    return
            except OSError:  # the CLI went away before its request was handed over
                return
            # No time limit on writing the response back: one would cut off a CLI that reads
            # slowly, and a CLI that never reads holds only this connection's thread.
            self.connection.settimeout(None)
            try:
                self._stream(number)
            except OSError:  # the CLI hung up: the host stops the response it is sending
                _mark(folder / f'{number}.gone')

        def _take(self, number: int) -> bool:
            """Read the request and hand it to the host; answer it here if it is refused."""
            line = self.rfile.readline(HEAD_LIMIT + 1)
            try:
                method, target, headers, body = _read(line, self.rfile, limit)
                if method != 'POST' or target.partition('?')[0] not in paths:
                    raise RefusedError(403, 'The DeepGym relay forwards only the model API calls')
            except RefusedError as refused:
                shown = line.decode('latin-1').strip()[:SHOWN]
                record = {'request': shown, 'length': len(line), 'status': refused.status}
                with contextlib.suppress(OSError):  # a full disk loses the record, not the answer
                    _publish(folder / f'{number}.refused', json.dumps(record).encode())
                self._answer(refused.status, str(refused))
                return False
            head = {'method': method, 'target': target, 'headers': headers}
            try:
                request = json.dumps(head).encode() + b'\n' + body
                _hand_over(folder / f'{number}.request', request)
            except OSError:  # the sandbox cannot hold it (its disk is full, say): the host ends
                _mark(folder / f'{number}.failed')  # the run, which the agent may have caused
                raise
            return True  # the body is the host's now: none of it stays here while it waits

        def _answer(self, status: int, message: str) -> None:
            body = error_body(message)
            self.wfile.write(
                f'HTTP/1.1 {status} {HTTPStatus(status).phrase}\r\n'
                'Content-Type: application/json\r\n'
                f'Content-Length: {len(body)}\r\nConnection: close\r\n\r\n'.encode()
                + body
            )

        def _stream(self, number: int) -> None:
            chunked = False
            for kind, payload in _frames(folder, number, lambda: _hung_up(self.connection)):
                if kind == HEAD:
                    head = json.loads(payload)
                    names = {name.lower() for name, _ in head['headers']}
                    chunked = 'content-length' not in names
                    lines = [
                        f'HTTP/1.1 {head["status"]} {head["reason"]}',
                        *(f'{name}: {value}' for name, value in head['headers']),
                        'Connection: close',
                        *(['Transfer-Encoding: chunked'] if chunked else []),
                    ]
                    self.wfile.write(('\r\n'.join(lines) + '\r\n\r\n').encode('latin-1'))
                elif kind == DATA and payload:
                    self.wfile.write(
                        b'%x\r\n%s\r\n' % (len(payload), payload) if chunked else payload
                    )
                elif kind == END:
                    if chunked:
                        self.wfile.write(b'0\r\n\r\n')
                    return
                elif kind == FAILED:  # closing before the end tells the CLI it broke off
                    return

    return Relay


def _hold_in_memory(folder: Path, limit: int) -> None:
    """Mount a memory file system on *folder*, so that the run's model calls go on after its work
    filled the disk. It takes memory only for what it holds: responses on their way and, once the
    disk is full, requests. That is at most a tenth of the sandbox's, or *limit*. A sandbox that
    mounts nothing keeps them on its disk. The host unmounts it (deepgym.cli_runtime.execute_cli).
    """
    size = min(limit, _memory() // 10)
    options = ['-t', 'tmpfs', '-o', f'size={size},mode=700,nosuid,nodev,noexec', 'deepgym-relay']
    with contextlib.suppress(OSError):  # no mount program
        subprocess.run(['mount', *options, str(folder)], capture_output=True, check=False)


def _memory() -> int:
    """How many bytes of memory the sandbox has: the machine's, or its container's limit."""
    memory = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
    for limit in MEMORY_LIMITS:
        with contextlib.suppress(OSError, ValueError):  # no such file, or its word for no limit
            memory = min(memory, int(Path(limit).read_text()))
    return memory


def _hand_over(path: Path, request: bytes) -> None:
    """Leave *request* at *path* for the host: as a link to a file on the disk, as long as that has
    room, since a busy sandbox has little memory to spare; else in the relay folder, half of which
    stays free for responses. The host's poll deletes both."""
    kept = path.parent.with_name('requests') / path.stem
    try:
        kept.parent.mkdir(mode=0o700, exist_ok=True)
        kept.write_bytes(request)
        return path.symlink_to(kept)
    except OSError:  # the disk is full
        with contextlib.suppress(OSError):
            kept.unlink()
    with _ONE_AT_A_TIME:  # each looks at the room that the ones before it left
        room = os.statvfs(path.parent)
        if 2 * (room.f_bavail * room.f_frsize - len(request)) < room.f_blocks * room.f_frsize:
            raise OSError(errno.ENOSPC, 'No room for a request', str(path))
        _publish(path, request)


def _read(line: bytes, stream: BinaryIO, limit: int) -> tuple[str, str, list[list[str]], bytes]:
    """Read the request whose first *line* came from *stream*: its method, target, headers (as
    sent, in order, each value decoded byte for byte) and body.

    Raises:
        RefusedError: If the request is malformed, cut off, larger than allowed, has a body
            of no stated length, or is not sent in time.
    """
    try:
        return _parsed(line, stream, limit)
    except TimeoutError:
        raise RefusedError(408, 'Request not sent in time') from None


def _parsed(line: bytes, stream: BinaryIO, limit: int) -> tuple[str, str, list[list[str]], bytes]:
    parts = line.rstrip(b'\r\n').split(b' ')
    if len(parts) != 3 or not _TOKEN.fullmatch(parts[0]) or not _TARGET.fullmatch(parts[1]):
        raise RefusedError(400, 'Malformed request line')
    if parts[2] not in (b'HTTP/1.1', b'HTTP/1.0'):
        raise RefusedError(400, 'Malformed request line')
    headers, size = [], len(line)
    while True:
        field = stream.readline(HEAD_LIMIT + 1)
        size += len(field)
        if size > HEAD_LIMIT:
            raise RefusedError(431, 'Request head too large')
        if not field.endswith(b'\n'):
            raise RefusedError(400, 'Request cut off')
        if field in (b'\r\n', b'\n'):
            break
        name, colon, value = field.rstrip(b'\r\n').partition(b':')
        value = value.strip(b' \t')
        if not colon or not _TOKEN.fullmatch(name) or not _VALUE.fullmatch(value):
            raise RefusedError(400, 'Malformed header')
        headers.append([name.decode('latin-1'), value.decode('latin-1')])
    lengths = [value for name, value in headers if name.lower() == 'content-length']
    if any(name.lower() == 'transfer-encoding' for name, _ in headers):
        raise RefusedError(411, 'A request body needs a Content-Length')
    if len(lengths) > 1 or (lengths and not (lengths[0].isascii() and lengths[0].isdecimal())):
        raise RefusedError(400, 'Malformed Content-Length')
    try:
        length = int(lengths[0]) if lengths else 0
    except ValueError:  # more digits than Python turns into a number
        raise RefusedError(400, 'Malformed Content-Length') from None
    if length > limit:
        raise RefusedError(413, 'Request larger than the model API takes')
    body = stream.read(length)
    if len(body) != length:
        raise RefusedError(400, 'Request cut off')
    method, target = (part.decode('latin-1') for part in parts[:2])
    return method, target, headers, body


def _publish(path: Path, data: bytes) -> None:
    """Write *path* whole: the host's poll never sees a part of it."""
    part = path.with_name(path.name + '.part')
    try:
        part.write_bytes(data)
        os.replace(part, path)
    except OSError:
        with contextlib.suppress(FileNotFoundError):  # it may have failed before there was one
            part.unlink()  # its room is for others
        raise


def _mark(path: Path) -> None:
    """Leave an empty file for the host's poll, which needs no room on a full disk."""
    with contextlib.suppress(OSError):  # a sandbox that cannot take even that is the run's end
        path.touch()


def _hung_up(connection: socket.socket) -> bool:
    """Whether the CLI closed *connection*: it sends nothing more after its request."""
    if not select.select([connection], [], [], 0)[0]:
        return False
    return connection.recv(1, socket.MSG_PEEK) == b''


def _frames(
    folder: Path, number: int, hung_up: Callable[[], bool]
) -> Iterator[tuple[bytes, bytes]]:
    """Yield the frames the host writes for request *number*, in order, each once it is whole.

    An upload may land in pieces, so a frame is read once its file holds the length it states.

    Raises:
        ConnectionResetError: If the CLI hangs up while a frame is awaited.
    """
    for index in count():
        path = folder / f'{number}.{index}'
        while True:
            try:
                data = path.read_bytes()
            except FileNotFoundError:
                data = b''
            if len(data) >= 9 and len(data) == 9 + int.from_bytes(data[1:9], 'big'):
                break
            if hung_up():
                raise ConnectionResetError('The CLI hung up')
            time.sleep(0.005)
        path.unlink()
        yield data[:1], data[9:]
