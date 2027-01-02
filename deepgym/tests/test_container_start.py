"""Why a container does not start. A public registry may not answer, which is not the fault of the
image that names it. Anything else may be."""

from __future__ import annotations

import subprocess

import httpx
import pytest

from deepgym.exceptions import ProviderUnavailableError, SandboxError
from deepgym.sandboxes import open_sandbox
from deepgym.sandboxes.docker import DockerContainer

_HUB = 'docker: Error response from daemon: Get "https://registry-1.docker.io/v2/": '
_NET = 'net/http: request canceled while waiting for connection (Client.Timeout exceeded)'
_PULLS = "Unable to find image 'python:3.12' locally\n3.12: Pulling from library/python\n"


@pytest.mark.parametrize(
    ('said', 'down'),
    [
        (f'{_HUB}dial tcp: lookup registry-1.docker.io: no such host', True),
        (f'{_HUB}{_NET}', True),
        ('Error: failed to pull image (NIOConnectionError(host: "x"))', True),
        # The registry's own server errors, in the words of Docker, containerd and Apple.
        (f'{_HUB}received unexpected HTTP status: 503 Service Unavailable', True),
        ('docker: unexpected status from HEAD request to https://x/500: 502 Bad Gateway', True),
        ('Error: HTTP request to https://x/v2/ failed with response: 500 Internal', True),
        # What the image names: no such repository or tag, or more than its registry allows.
        ('docker: pull access denied for team/tool, repository does not exist', False),
        ('docker: unexpected status from HEAD request to https://x/500: 404 Not Found', False),
        ('docker: toomanyrequests: You have reached your pull rate limit', False),
        ('docker: Cannot connect to the Docker daemon', False),
    ],
)
def test_why_a_container_does_not_start(
    said: str, down: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reason starts with the error, not with what was printed while the image was pulled."""

    def run(argv: list[str], **options: object) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(argv, 125, b'', f'{_PULLS}{said}\n\nRun ...'.encode())

    monkeypatch.setattr(subprocess, 'run', run)

    with pytest.raises(SandboxError) as failed:
        open_sandbox('docker', 'python:3.12')

    assert str(failed.value).splitlines()[0] == f'Failed to start container: {said}'
    assert isinstance(failed.value, ProviderUnavailableError) is down


@pytest.mark.parametrize('spelled', ['Range', 'range'], ids=['up to 26', 'since 27'])
def test_a_machine_with_one_cpu_gives_each_container_that_one(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, spelled: str
) -> None:
    said = f'docker: Error response from daemon: {spelled} of CPUs is from 0.01 to 1.00, as there'
    asked = []

    def run(argv: list[str], **options: object) -> subprocess.CompletedProcess:
        if argv[1] != 'run':
            return subprocess.CompletedProcess(argv, 0, b'null', b'')
        asked.append(argv[argv.index('--cpus') + 1])
        code, error = (125, f'{said} are only 1 CPUs available') if asked[-1] == '2' else (0, '')
        return subprocess.CompletedProcess(argv, code, b'', error.encode())

    monkeypatch.setattr(DockerContainer, 'cpus', '2')
    monkeypatch.setattr(subprocess, 'run', run)

    for _ in range(3):
        open_sandbox('docker', 'python:3.12')

    assert asked == ['2', '1', '1', '1']
    assert caplog.messages == ['docker has 1 CPU, so each sandbox gets 1 in place of 2.']


@pytest.mark.parametrize(
    ('image', 'public'),
    [
        ('python', True),
        ('team/tool:1', True),
        ('ghcr.io/team/tool', True),
        # One that this environment alone names: mistyped, or a registry of its own.
        ('ghrc.io/team/tool', False),
        ('localhost:5000/tool', False),
    ],
)
def test_whose_registry_does_not_answer(
    image: str, public: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    said = b'docker: Error response from daemon: Get "https://...": dial tcp: no such host'
    monkeypatch.setattr(
        subprocess,
        'run',
        lambda argv, **options: subprocess.CompletedProcess(argv, 125, b'', said),
    )

    with pytest.raises(SandboxError) as failed:
        open_sandbox('docker', image)

    assert isinstance(failed.value, ProviderUnavailableError) is public


@pytest.mark.parametrize('status', [None, 503, 404])
def test_a_registry_that_deepgym_reads(status: int | None, monkeypatch: pytest.MonkeyPatch) -> None:
    """E2B gets its images from there. A refusal is another matter: the image's."""
    from deepgym.sandboxes.registry import resolve_image

    def answer(request: httpx.Request) -> httpx.Response:
        if status is None:
            raise httpx.ConnectTimeout('')
        return httpx.Response(status, request=request)

    client = httpx.Client
    monkeypatch.setattr(
        httpx, 'Client', lambda **kw: client(transport=httpx.MockTransport(answer), **kw)
    )

    with pytest.raises(SandboxError, match='public image team/tool:7 for E2B') as failed:
        resolve_image('team/tool:7')

    assert isinstance(failed.value, ProviderUnavailableError) is (status != 404)
    assert ('ConnectTimeout' in str(failed.value)) is (status is None)
