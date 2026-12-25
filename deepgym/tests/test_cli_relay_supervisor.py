"""The CLI supervisor in a host relay run: it serves the relay, not a provider tunnel, and
hands the CLI the port its bridge bound."""

import json
import shutil
import socket
import socketserver
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from deepgym import _cli_worker
from deepgym._cli_relay_worker import RELAY_PORT
from deepgym.cli_relay import RELAY_WORKER
from tests.test_cli_runtime import _eventually

ENDPOINT = f'http://127.0.0.1:{RELAY_PORT}'


def _supervise(
    monkeypatch, folder: Path, config: dict, bound: str | None = '24680', clock: list | None = None
) -> dict:
    """Run the supervisor on *config* with its processes stood in for; the bridge binds
    *bound* (None: it dies first). With a *clock*, the supervisor's time (seconds, in
    clock[0]) passes only as it sleeps, and the bridge binds during the supervisor's first
    wait for it, not at launch. Return what it served and started, and the CLI's env."""
    shutil.copy(RELAY_WORKER, folder / 'relay.py')
    base = {'provider': 'anthropic', 'timeout': 10, 'namespace': ['nsenter'], 'cwd': str(folder)}
    (folder / 'request.json').write_text(json.dumps({**base, 'prefix': ['setpriv'], **config}))
    seen: dict = {'served': [], 'started': [], 'env': {}}

    def popen(argv, **kwargs):
        seen['started'].append(argv)
        if 'bridge' not in argv:
            seen['env'] = kwargs['env']
        elif bound is not None and clock is None:
            (folder / 'port').write_text(bound)
        ended = 0 if 'bridge' not in argv else None if bound else 1  # a bound bridge serves on
        return SimpleNamespace(pid=999, poll=lambda: ended, wait=lambda **kwargs: 0)

    def sleep(seconds: float) -> None:
        clock[0] += seconds
        if any('bridge' in argv for argv in seen['started']):
            (folder / 'port').write_text(bound)

    if clock is not None:
        monkeypatch.setattr(_cli_worker.time, 'monotonic', lambda: clock[0])
        monkeypatch.setattr(_cli_worker.time, 'sleep', sleep)

    def server(path, handler):
        seen['served'].append(handler)
        return SimpleNamespace(
            serve_forever=lambda: None,
            shutdown=lambda: None,
            server_close=lambda: None,
            socket=SimpleNamespace(listen=lambda queue: seen.update(queue=queue)),
        )

    monkeypatch.setattr(_cli_worker.socketserver, 'ThreadingUnixStreamServer', server)
    monkeypatch.setattr(
        _cli_worker.threading, 'Thread', lambda **kwargs: SimpleNamespace(start=lambda: None)
    )
    monkeypatch.setattr(_cli_worker.subprocess, 'Popen', popen)
    monkeypatch.setattr(_cli_worker.os, 'pidfd_open', lambda pid: 123, raising=False)
    monkeypatch.setattr(_cli_worker.signal, 'pidfd_send_signal', lambda *args: None, raising=False)
    monkeypatch.setattr(_cli_worker.os, 'close', lambda fd: None)
    monkeypatch.setattr(_cli_worker.os, 'killpg', lambda *args: None)
    _cli_worker._supervise(folder)
    seen['status'] = json.loads((folder / 'status.json').read_text())
    return seen


RELAYED = {
    'argv': ['codex', '--config', f'openai_base_url="{ENDPOINT}"', '--', f'task {RELAY_PORT}'],
    'env': {'ANTHROPIC_BASE_URL': ENDPOINT, 'ANTHROPIC_API_KEY': 'deepgym-host-relay'},
    'relay': {'paths': ['/v1/messages'], 'limit': 1024},
}


def test_a_relay_run_hands_the_cli_the_port_its_bridge_bound(monkeypatch, tmp_path) -> None:
    seen = _supervise(monkeypatch, tmp_path, RELAYED)
    (handler,) = seen['served']
    assert handler.__name__ == 'Relay'  # the staged relay.py's, not the CONNECT tunnel's
    assert seen['queue'] == socket.SOMAXCONN  # an agent's helpers all call at once
    bridge, cli = seen['started']
    assert bridge[-2:] == ['bridge', str(tmp_path)]  # any free port: none to take first
    assert seen['env']['ANTHROPIC_BASE_URL'] == 'http://127.0.0.1:24680'
    assert cli[-4:] == [
        '--config',
        'openai_base_url="http://127.0.0.1:24680"',
        '--',
        'task ' + RELAY_PORT,
    ]
    assert not {'HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy'} & set(seen['env'])
    assert seen['status']['exit_code'] == 0


def test_a_bridge_that_cannot_listen_fails_the_run_before_the_cli_starts(
    monkeypatch, tmp_path
) -> None:
    seen = _supervise(monkeypatch, tmp_path, RELAYED, bound=None)
    assert seen['status']['error'] == 'Could not start the isolated provider proxy'
    assert len(seen['started']) == 1  # the CLI never started,
    assert not (tmp_path / 'output').exists()  # which is how the host's poll tells it


def test_a_tunnel_run_gives_the_cli_its_proxy_as_before(monkeypatch, tmp_path) -> None:
    seen = _supervise(monkeypatch, tmp_path, {'argv': ['claude'], 'env': {}}, bound='12345')
    assert seen['started'][0][-2:] == ['bridge', str(tmp_path)]
    assert seen['env']['HTTPS_PROXY'] == 'http://127.0.0.1:12345'


def test_forty_calls_at_once_all_get_through_to_the_relay(monkeypatch, tmp_path) -> None:
    # As many helpers of one agent can call in the same moment: through the port the CLI has, and
    # the socket behind it.
    class Echo(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            self.wfile.write(self.rfile.readline())

    monkeypatch.chdir(tmp_path)  # a socket's path has to be short
    relay = socketserver.ThreadingUnixStreamServer('proxy.sock', Echo)
    _cli_worker._take_many(relay)
    for serve in (relay.serve_forever, lambda: _cli_worker._bridge(Path('.'))):
        threading.Thread(target=serve, daemon=True).start()
    assert _eventually(Path('port').exists)
    port, together = int(Path('port').read_text()), threading.Barrier(40, timeout=30)

    def call(number: int) -> bytes:
        together.wait()
        with socket.create_connection(('127.0.0.1', port), timeout=30) as cli:
            cli.sendall(b'%d\n' % number)
            return cli.makefile('rb').readline()

    with ThreadPoolExecutor(40) as helpers:
        answers = list(helpers.map(call, range(40)))
    relay.shutdown()
    relay.server_close()
    assert answers == [b'%d\n' % number for number in range(40)]
