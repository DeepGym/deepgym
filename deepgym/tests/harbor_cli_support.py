"""Shared task and sandbox stand-ins for Harbor CLI sessions."""

import base64
import json
from pathlib import Path

import pytest

from deepgym import cli_runtime
from deepgym.harbor import HarborEnvironment
from deepgym.sandboxes import SandboxImage
from tests.agents.test_cli import stream
from tests.cli_relay_stand_ins import polled
from tests.test_harbor_isolation import _ENCODED, _PASS, _box
from tests.test_harbor_task_config import task_folder
from tests.test_sandboxes import FakeSandbox, provider_box


def _task(root: Path, *, permit: bool = False) -> HarborEnvironment:
    config = (
        'artifacts=["result.txt"]\n[environment]\nworkdir="/app"\ndocker_image="base"\n'
        f'allow_internet={str(permit).lower()}\n'
        '[verifier.environment]\ndocker_image="grader"\nnetwork_mode="public"'
    )
    return HarborEnvironment.from_dir(task_folder(root, config))


class StandIn:
    """Keep both sandbox histories and return a recorded CLI stream at the poll boundary."""

    failure = ''

    def __init__(self) -> None:
        self.agent = _box(_ENCODED, blocked=False)
        self.grader = _box(_PASS, blocked=False)
        self.agent.id, self.grader.id = 'solve', 'grade'
        self.opened: list[tuple[str, tuple[str, ...], bool]] = []
        self.config: dict = {}

    def create(
        self, image: str, egress: tuple[str, ...] = (), *, internet: bool = False
    ) -> FakeSandbox:
        self.opened.append((image, egress, internet))
        if image == 'grader':
            if self.config and not self.config['vm_context']:
                assert any('control.py stop' in c for c in self.agent.commands)
            return self.grader
        return self.agent

    def poll(self, *args: object) -> dict:
        name = self.config['argv'][0]
        events = stream(name)
        status = {'exit_code': 0, 'stop_reason': None, 'tree_stopped': self.failure != 'cleanup'}
        if self.failure == 'provider':
            events = [{'type': 'turn.failed', 'error': {'message': 'unexpected status 429'}}]
            status['exit_code'] = 1
        if self.failure == 'setup':
            events = []
            status['version_error'] = 'unsupported CLI'
        if self.failure == 'timeout':
            status.update(exit_code=-9, stop_reason='time_budget')
        data = ''.join(json.dumps(event) + '\n' for event in events).encode()
        return {
            'data': base64.b64encode(data).decode(),
            'started': bool(events),
            'status': status,
            'relay': polled(),
        }


@pytest.fixture(name='service')
def cli_service(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> StandIn:
    provider_box(monkeypatch, 'e2b')
    service = StandIn()
    monkeypatch.delenv('DEEPGYM_HARBOR_STRICT', raising=False)
    monkeypatch.setenv('CODEX_HOME', str(tmp_path / 'codex'))
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path / 'claude'))
    monkeypatch.setattr(
        'deepgym.sandboxes.e2b.images.cli_template', lambda name, resources: f'{name}-cli'
    )
    monkeypatch.setattr('deepgym.sandboxes.sandbox_class', lambda name: service.create)
    monkeypatch.setattr(cli_runtime, '_poll', service.poll)
    monkeypatch.setattr(
        service.agent,
        'booted_image',
        lambda: SandboxImage('base-cli', None, 'fixture'),
        raising=False,
    )
    upload = service.agent.upload

    def record(content: bytes, path: str) -> None:
        if path.endswith('/request.json'):
            service.config = json.loads(content)
        upload(content, path)

    monkeypatch.setattr(service.agent, 'upload', record)
    return service
