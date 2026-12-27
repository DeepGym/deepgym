"""What a run on the API server failed with is what the Python client raises, with the reason."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from deepgym.api.app import app
from deepgym.api.deps import ServerDeepGym, get_deepgym
from deepgym.async_core import AsyncDeepGym
from deepgym.exceptions import DeepGymError, SandboxError, TimeoutError, VerifierError
from deepgym.models import Environment

_ENV = Environment(task='t', verifier_code='return 1.0\n')


def _run_on(server: httpx.AsyncBaseTransport, monkeypatch: pytest.MonkeyPatch) -> None:
    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, 'AsyncClient', lambda: client(transport=server))
    asyncio.run(AsyncDeepGym(api_url='http://testserver').run(_ENV, 'x'))


@pytest.mark.parametrize('error', [VerifierError, SandboxError, TimeoutError, DeepGymError])
def test_the_client_raises_what_the_run_failed_with(
    monkeypatch: pytest.MonkeyPatch, error: type[DeepGymError]
) -> None:
    def fails(*_: object) -> None:
        raise error('for this reason')

    monkeypatch.setenv('DEEPGYM_NO_AUTH', 'true')
    monkeypatch.setattr(ServerDeepGym, 'run', fails)
    monkeypatch.setitem(app.dependency_overrides, get_deepgym, lambda: ServerDeepGym(mode='local'))

    with pytest.raises(error, match=': for this reason$') as raised:
        _run_on(httpx.ASGITransport(app=app), monkeypatch)
    assert type(raised.value) is error


@pytest.mark.parametrize('said', [b'<html>', b'[]', b'{"detail": [{"msg": "Field required"}]}'])
def test_an_answer_without_a_reason_stays_an_http_error(
    monkeypatch: pytest.MonkeyPatch, said: bytes
) -> None:
    """A proxy in front of the server gives one, and so does the server for a wrong request."""
    server = httpx.MockTransport(lambda _: httpx.Response(504, content=said))

    with pytest.raises(httpx.HTTPStatusError, match='504 Gateway'):
        _run_on(server, monkeypatch)
