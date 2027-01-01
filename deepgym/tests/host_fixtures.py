"""A host with nothing of the developer's: no model credential, cloud setting or CLI home."""

import sys
from pathlib import Path

import pytest

from deepgym.factory import builder_path

_PLATFORM, _NODE = sys.platform, builder_path._node

# Every variable a host may name a model credential, endpoint, cloud provider or certificate
# file with, or switch metrics off, for its CLI agents on the host relay and its build agents; each
# test sets its own.
HOST_VARIABLES = (
    'ANTHROPIC_API_KEY',
    'ANTHROPIC_AUTH_TOKEN',
    'ANTHROPIC_BASE_URL',
    'ANTHROPIC_CUSTOM_HEADERS',
    'ANTHROPIC_VERTEX_BASE_URL',
    'ANTHROPIC_VERTEX_PROJECT_ID',
    'ANTHROPIC_WORKSPACE_ID',
    'CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC',
    'CLAUDE_CODE_OAUTH_TOKEN',
    'CLAUDE_CODE_SKIP_VERTEX_AUTH',
    'CLAUDE_CODE_USE_ANTHROPIC_AWS',
    'CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD',
    'CLAUDE_CODE_USE_BEDROCK',
    'CLAUDE_CODE_USE_FOUNDRY',
    'CLAUDE_CODE_USE_GATEWAY',
    'CLAUDE_CODE_USE_MANTLE',
    'CLAUDE_CODE_USE_VERTEX',
    'CLAUDE_CONFIG_DIR',
    'CLOUD_ML_REGION',
    'CLOUDSDK_CONFIG',
    'CODEX_API_KEY',
    'CODEX_HOME',
    'DISABLE_ERROR_REPORTING',
    'DISABLE_TELEMETRY',
    'DO_NOT_TRACK',
    'GOOGLE_APPLICATION_CREDENTIALS',
    'NODE_EXTRA_CA_CERTS',
    'OPENAI_API_KEY',
    'SSL_CERT_FILE',
)


@pytest.fixture
def bare_host(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A host with no model credential of its own, no Node and a home with no CLI settings. Its
    stored Claude Code login is a file in that home, as on Linux: no test reaches a keychain. All
    that a build checks for before it starts works there: no test starts a container
    (test_builder_start.py checks that check)."""
    for name in HOST_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setattr('sys.platform', 'linux')
    monkeypatch.setattr(builder_path, '_node', lambda path: {})
    for start in ('builder', 'builder_resume'):
        ready = f'deepgym.factory.{start}.check_ready'
        monkeypatch.setattr(ready, lambda agent, mode, image: '')
        monkeypatch.setattr(f'deepgym.factory.{start}.check_node', lambda agent, binary: None)
    monkeypatch.setattr('deepgym.factory.host_cli.check_cli', lambda agent, binary, source: '')
    monkeypatch.setattr('deepgym.factory.host_cli.check_claude', lambda banner: None)
    return tmp_path


@pytest.fixture
def cli_host(bare_host: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The same for programs that really run there: they need this system's rules. Its Node is
    this machine's."""
    monkeypatch.setattr('sys.platform', _PLATFORM)
    monkeypatch.setattr(builder_path, '_node', _NODE)
    _NODE.cache_clear()  # It is kept by PATH, and two tests can get a folder of the same name.
    return bare_host
