"""A credential that an error repeats is not kept: not in an answer of the API, nor in its log."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Iterator

import pytest
from fastapi.testclient import TestClient

from deepgym.api import app as app_module
from deepgym.api import routes
from deepgym.api.app import app as api_app
from deepgym.api.deps import ServerDeepGym, get_deepgym
from deepgym.exceptions import DeepGymError, SandboxError, TimeoutError, VerifierError
from deepgym.session import GraderSetupTimeoutError, LocalBackend
from tests.repeated_credentials import Repeated, repeated_fixture  # noqa: F401

_RUN = {'environment': {'task': 't', 'verifier_code': 'return 1.0\n'}, 'model_output': 'x'}
_BATCH = {'environment': _RUN['environment'], 'outputs': ['x']}
_EPISODE = {'environment': {'task': 't', 'max_steps': 1}}


def _raises(error: Exception) -> Callable[..., object]:
    def fail(*args: object, **kwargs: object) -> object:
        raise error

    return fail


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """The API without a key, on this machine. Entering it runs its jobs."""
    monkeypatch.setenv('DEEPGYM_NO_AUTH', 'true')
    monkeypatch.setenv('DEEPGYM_ALLOW_LOCAL_EXEC', 'true')
    monkeypatch.delenv('DEEPGYM_API_KEY', raising=False)
    monkeypatch.setitem(
        api_app.dependency_overrides, get_deepgym, lambda: ServerDeepGym(mode='local')
    )
    with TestClient(api_app) as client:
        yield client


@pytest.mark.parametrize(
    ('error', 'status', 'words'),
    [
        (VerifierError, 422, 'Verifier error: '),
        (SandboxError, 502, 'Sandbox error: '),
        (GraderSetupTimeoutError, 502, 'Sandbox error: '),
        (TimeoutError, 504, 'Timed out, no verdict: '),
        (DeepGymError, 500, 'DeepGym error: '),
    ],
)
@pytest.mark.parametrize(
    ('path', 'body', 'method'),
    [
        ('run', _RUN, 'run'),
        ('run/batch', _BATCH, 'run_batch'),
        ('eval', {'suite': 'medium', 'model_outputs': {}}, 'eval'),
    ],
    ids=['run', 'batch', 'eval'],
)
def test_an_answer_of_the_api(
    api: TestClient,
    repeated: Repeated,
    error: type[DeepGymError],
    status: int,
    words: str,
    path: str,
    body: dict[str, object],
    method: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ServerDeepGym, method, _raises(error(repeated.said)))

    answer = api.post(f'/v1/{path}', json=body)

    said = answer.json()['detail']
    assert (answer.status_code, said.startswith(words)) == (status, True)
    assert repeated.hidden_in(said)


def test_a_job_of_the_api(
    api: TestClient, repeated: Repeated, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ServerDeepGym, 'run', _raises(RuntimeError(repeated.said)))
    job = api.post('/v1/jobs/run', json=_RUN).json()

    ends = time.monotonic() + 30
    while job['status'] not in ('completed', 'failed') and time.monotonic() < ends:
        time.sleep(0.02)
        job = api.get(f'/v1/jobs/{job["id"]}').json()

    assert job['status'] == 'failed' and repeated.hidden_in(job['error'])


def test_a_session_of_the_api_that_was_not_deleted(
    api: TestClient,
    repeated: Repeated,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    opened = api.post('/v1/sessions', json=_EPISODE).json()['session_id']
    with monkeypatch.context() as patched:
        patched.setattr(LocalBackend, 'close', _raises(SandboxError(repeated.said)))
        answer = api.delete(f'/v1/sessions/{opened}')
        assert answer.status_code == 502 and repeated.hidden_in(answer.json()['detail'])
        assert repeated.hidden_in(caplog.text)

        caplog.clear()
        routes.sweep_sessions(0)
        assert f'Closing session {opened} failed' in caplog.text
        assert repeated.hidden_in(caplog.text) and 'Traceback' in caplog.text
    routes.sweep_sessions(0)  # now its sandbox goes


async def test_a_server_that_does_not_start(
    repeated: Repeated, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv('DEEPGYM_NO_AUTH', 'true')
    monkeypatch.setenv('DEEPGYM_ALLOW_LOCAL_EXEC', 'true')
    monkeypatch.setattr('deepgym.api.deps.get_deepgym', _raises(RuntimeError(repeated.said)))

    with pytest.raises(SystemExit):
        async with app_module._lifespan(api_app):
            pytest.fail('it started')

    assert 'Failed to initialize' in caplog.text and repeated.hidden_in(caplog.text)


async def test_a_sweep_that_fails(
    repeated: Repeated, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(routes, 'SESSION_SWEEP_INTERVAL_S', 0.01)
    monkeypatch.setattr(routes, 'sweep_sessions', _raises(RuntimeError(repeated.said)))

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(routes.sweep_sessions_forever(), 0.5)

    assert 'Session sweep failed' in caplog.text and repeated.hidden_in(caplog.text)
