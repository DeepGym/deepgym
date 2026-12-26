"""What a process that ends sends to E2B through the installed client of E2B's, which a server here
answers: the stand-ins of the other tests take any option, and end no process."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

pytest.importorskip('e2b')

_MADE = {'sandboxID': 'made', 'templateID': 'base', 'clientID': 'any', 'envdVersion': '0.5.0'}
_LISTED = {
    **_MADE, 'startedAt': '2026-01-01T00:00:00Z', 'endAt': '2026-01-02T00:00:00Z', 'cpuCount': 2,
    'memoryMB': 512, 'diskSizeMB': 512, 'state': 'running', 'expiresAt': None,
    'pausedRetentionSeconds': None,
}  # fmt: skip

# A sandbox whose answer reaches nobody, and a snapshot that E2B does not delete while it runs. The
# program's own exit handler, which runs last, says whether a Ctrl-C does what it did before.
_PROCESS = """
import atexit, signal, sys
before = signal.SIG_IGN if 'ignores' in sys.argv else signal.default_int_handler
signal.signal(signal.SIGINT, before)  # a shell's background job, such as these tests, ignores it
atexit.register(lambda: print(signal.getsignal(signal.SIGINT) == before, flush=True))
from e2b import Sandbox
from deepgym.sandboxes.e2b import leftovers

leftovers._LISTED_S = 0
Sandbox.create(metadata=leftovers.asked(), timeout=60)
leftovers.delete_snapshot('kept')
print('the end', flush=True)
"""


class Api(ThreadingHTTPServer):
    """E2B's API with one sandbox. If it ``hangs``, it never answers a listing."""

    daemon_threads = True

    def __init__(self, hangs: bool) -> None:
        super().__init__(('127.0.0.1', 0), _Handler)
        self.hangs, self.labels = hangs, {}
        self.deleted: list[str] = []
        self.listing, self.over = threading.Event(), threading.Event()


class _Handler(BaseHTTPRequestHandler):
    server: Api
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args: object) -> None:
        pass

    def _answer(self, status: int, body: object = None) -> None:
        said = b'' if body is None else json.dumps(body).encode()
        self.send_response(status)
        self.send_header('content-type', 'application/json')
        self.send_header('content-length', str(len(said)))
        self.end_headers()
        self.wfile.write(said)

    def do_POST(self) -> None:
        asked = json.loads(self.rfile.read(int(self.headers['content-length'])))
        self.server.labels = asked['metadata']
        self._answer(201, _MADE)

    def do_GET(self) -> None:
        self.server.listing.set()
        if self.server.hangs:
            self.server.over.wait(60)
        [wanted] = parse_qs(urlsplit(self.path).query)['metadata']
        asked = {name: value for name, [value] in parse_qs(wanted).items()}
        ours = asked.items() <= self.server.labels.items()
        self._answer(200, [{**_LISTED, 'metadata': self.server.labels}] if ours else [])

    def do_DELETE(self) -> None:
        if self.path == '/templates/kept' and not self.server.deleted:
            return self._answer(400, {'code': 400, 'message': 'a sandbox runs from it'})
        self.server.deleted.append(self.path)
        self._answer(204)


@pytest.fixture
def process(request: pytest.FixtureRequest) -> Iterator[tuple[Api, subprocess.Popen[str]]]:
    """E2B, and a process that made something there."""
    hangs, *options = request.param
    server = Api(hangs)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env = {
        **os.environ,
        'E2B_API_URL': f'http://127.0.0.1:{server.server_port}',
        'E2B_DOMAIN': 'e2b.invalid',  # where a client that ignores the line above would ask
        'E2B_API_KEY': 'e2b_' + '0' * 40,
    }
    command = [sys.executable, '-c', _PROCESS, *options]
    pipe, root = subprocess.PIPE, Path(__file__).parents[1]
    with subprocess.Popen(command, cwd=root, env=env, stdout=pipe, stderr=pipe, text=True) as ran:
        yield server, ran
        ran.kill()
    server.over.set()
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize('process', [(False,)], indirect=True, ids=['E2B answers'])
def test_python_deletes_what_is_left_when_it_ends(
    process: tuple[Api, subprocess.Popen[str]],
) -> None:
    """The sandbox, and then the snapshot that E2B refused to delete before."""
    e2b, ran = process
    said, log = ran.communicate(timeout=60)
    assert said == 'the end\nTrue\n' and ran.returncode == 0, log
    assert e2b.deleted == ['/sandboxes/made', '/templates/kept'], log


@pytest.mark.parametrize('process', [(True,)], indirect=True, ids=['E2B hangs'])
def test_one_ctrl_c_ends_it(process: tuple[Api, subprocess.Popen[str]]) -> None:
    """At once, though E2B's client holds one back until its request ends."""
    e2b, ran = process
    assert e2b.listing.wait(60)
    time.sleep(0.5)
    started = time.monotonic()
    ran.send_signal(signal.SIGINT)
    ran.communicate(timeout=60)
    assert time.monotonic() - started < 5 and not e2b.deleted


@pytest.mark.parametrize('process', [(True, 'ignores')], indirect=True, ids=['E2B hangs'])
def test_a_program_that_ignores_ctrl_c_goes_on_doing_so(
    process: tuple[Api, subprocess.Popen[str]],
) -> None:
    e2b, ran = process
    assert e2b.listing.wait(60)
    ran.send_signal(signal.SIGINT)
    time.sleep(0.5)
    assert ran.poll() is None
    e2b.over.set()
    said, log = ran.communicate(timeout=60)
    assert said == 'the end\nTrue\n' and ran.returncode == 0 and e2b.deleted, log
