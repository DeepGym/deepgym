"""In-memory provider SDKs for the agent loop tests."""

import sys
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
