"""In-memory provider SDKs for the agent loop tests."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


class FakeClient:
    def __init__(self, responses):
        self.responses = self.messages = self
        self.results = iter(responses)
        self.requests = []
        self.closed = False

    def create(self, **kwargs):
        self.requests.append(kwargs)
        response = next(self.results)
        if isinstance(response, Exception):
            raise response
        return SimpleNamespace(model_dump=lambda **_: response)

    def stream(self, **kwargs):
        return _Stream(self.create(**kwargs))  # raises like a failed request

    def close(self):
        self.closed = True


class _Stream:
    def __init__(self, response):
        self.response = response

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):  # a complete fake stream ends with message_stop
        yield SimpleNamespace(type='message_stop')

    @property
    def current_message_snapshot(self):
        return self.response


@pytest.fixture
def sdk(monkeypatch):
    def install(provider, responses):
        client = FakeClient(responses)

        def constructor(**kwargs):
            assert kwargs['max_retries'] == 4
            return client

        module = SimpleNamespace(
            APIError=RuntimeError,
            **{'Anthropic' if provider == 'anthropic' else 'OpenAI': constructor},
        )
        monkeypatch.setitem(sys.modules, provider, module)
        return client

    return install


# Every variable a host may name a model credential or endpoint with, for its CLI agents on the
# host relay; each test sets its own.
_HOST_VARIABLES = (
    'ANTHROPIC_API_KEY',
    'ANTHROPIC_AUTH_TOKEN',
    'ANTHROPIC_BASE_URL',
    'ANTHROPIC_CUSTOM_HEADERS',
    'ANTHROPIC_WORKSPACE_ID',
    'CLAUDE_CODE_OAUTH_TOKEN',
    'CLAUDE_CONFIG_DIR',
    'CODEX_API_KEY',
    'CODEX_HOME',
    'OPENAI_API_KEY',
)


@pytest.fixture
def bare_host(monkeypatch, tmp_path: Path) -> Path:
    """A host with no model credential of its own and a home with no CLI settings."""
    for name in _HOST_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('HOME', str(tmp_path))
    return tmp_path
