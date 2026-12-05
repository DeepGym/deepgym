"""How the CLI supervisor starts the CLI's transport, in either mode: its bridge's port, and what a
failure before the CLI starts means for the run's verdict."""

import re
import socketserver
import threading
import time
from pathlib import Path

import pytest

from deepgym import _cli_worker, cli_runtime
from deepgym.exceptions import SandboxError, SandboxUnreachableError
from deepgym.models import Action
from deepgym.session import SandboxBackend
from tests.test_cli_runtime import _eventually, _session, request
from tests.test_sandboxes import _USERS, FakeSandbox

_BRIDGE = 'Could not start the isolated provider proxy'
_ENDINGS = {
    # The supervisor's own setup, on the policy's first action: nothing it did can be why (its
    # port is any free one, so there was none to take first).
    'own-setup-first-action': (_BRIDGE, False, False, False),
    # The same once the policy has acted: an earlier step can have filled the disk, say.
    'own-setup-after-a-step': (_BRIDGE, True, False, True),
    'disk-full': ('[Errno 28] No space left on device', False, False, True),
    'spawn-failed': ('[Errno 11] Resource temporarily unavailable', False, False, True),
    'after-the-cli-started': (_BRIDGE, False, True, True),
}


@pytest.mark.parametrize(('error', 'acted', 'started', 'verdict'), _ENDINGS.values(), ids=_ENDINGS)
def test_a_supervision_failure_has_no_verdict_only_when_nothing_the_policy_did_can_be_why(
    monkeypatch, error, acted, started, verdict
) -> None:
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    status = {'exit_code': -1, 'stop_reason': None, 'error': error}
    gone = {'data': '', 'status': status, 'alive': False, 'started': started}
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: gone)
    monkeypatch.setattr(backend, 'verify', lambda *args, **kwargs: pytest.fail('graded'))
    session = _session(backend)
    if acted:
        session.step(Action(action_type='bash', content='true'))
    with pytest.raises(SandboxError, match=re.escape(error)) as raised:
        session.run_cli(request(timeout=None), lambda event: None)
    assert isinstance(raised.value, SandboxUnreachableError) is not verdict
    assert session.score().has_verdict is verdict


def test_the_supervisor_reports_its_bridge_failure_as_one_of_its_own() -> None:
    # What the supervisor writes is what the host looks for: tests/test_cli_relay_supervisor.py
    # runs it to that failure.
    assert _BRIDGE in cli_runtime._SETUP_FAILURES
    assert f"raise RuntimeError('{_BRIDGE}')" in Path(_cli_worker.__file__).read_text()


def test_two_runs_bridges_listen_side_by_side_on_free_ports(monkeypatch, tmp_path) -> None:
    # The system picks the port: no process can hold it first, and runs never collide.
    release = threading.Event()
    monkeypatch.setattr(socketserver.BaseServer, 'serve_forever', lambda self, *a: release.wait(30))
    folders = [tmp_path / 'one', tmp_path / 'two']
    bridges = []
    for folder in folders:
        folder.mkdir()
        bridges.append(threading.Thread(target=_cli_worker._bridge, args=(folder,), daemon=True))
        bridges[-1].start()
    try:
        assert _eventually(lambda: all((folder / 'port').exists() for folder in folders))
        assert len({(folder / 'port').read_text() for folder in folders}) == 2
    finally:
        release.set()
        for bridge in bridges:
            bridge.join(30)


def test_the_port_file_holds_the_whole_port_when_it_appears(monkeypatch, tmp_path) -> None:
    def slowly(path: Path, text: str, *args: object, **kwargs: object) -> int:
        with open(path, 'w') as file:  # there, empty, a moment before its text
            file.flush()
            time.sleep(0.3)
            return file.write(text)

    monkeypatch.setattr(Path, 'write_text', slowly)
    monkeypatch.setattr(socketserver.BaseServer, 'serve_forever', lambda self, *args: None)
    seen = []

    def watch() -> None:
        while not (tmp_path / 'port').exists():
            time.sleep(0.001)
        seen.append((tmp_path / 'port').read_text())

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    _cli_worker._bridge(tmp_path)
    watcher.join(10)
    assert seen and seen[0].isdecimal()
