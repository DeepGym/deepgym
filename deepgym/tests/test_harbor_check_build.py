"""``deepgym check`` on a Harbor task that gets no image, against stand-in E2B sandboxes. A
failed build, an image its registry does not have, or a task E2B refuses before its build
fails the check; E2B or the registry failing leaves it inconclusive; any other error stops
the check. None of them is ever a score."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import httpx
import pytest

from deepgym.sandboxes import places
from deepgym.sandboxes.protocol import SandboxResources
from tests.e2b_image_support import Registry, Template
from tests.harbor_grade_support import (  # noqa: F401
    E2B,
    check_command,
    check_logs,
    e2b_fixture,
    stub_registry,
)

_REQUESTED = f'E2B build requested {SandboxResources()}'
_BUSY = '503: Service temporarily unavailable, please retry.'
_LIMITED = '429: Rate limit exceeded, please try again later.'
_UPLOAD = 'https://storage.example/upload'
_UPLOAD_FAILED = f'{_REQUESTED}: Failed to upload file:'


def _busy(_: ModuleType) -> Exception:
    """E2B answering 503, as its SDK raises it: with the status, and not as one of its
    sandbox errors, so the build passes it on as it is."""
    return type('ServiceBusyException', (Exception,), {'status_code': 503})(_BUSY)


def _rate_limited(sdk: ModuleType) -> Exception:
    """E2B answering 429, as its SDK raises it: a sandbox error with the status. It is asked
    for the build again then, for ten minutes."""
    limited = sdk.SandboxException(_LIMITED)
    limited.status_code = 429
    return limited


def _upload_failed(error: Exception) -> Callable[[ModuleType], Exception]:
    """The build failing to upload the task's files on *error*, as E2B's SDK raises that:
    its upload error, raised while it handles *error*, so *error* is only its context."""

    def failure(sdk: ModuleType) -> Exception:
        upload = type('FileUploadException', (sdk.BuildException,), {})
        failed = upload(f'Failed to upload file: {error}')
        failed.__context__ = error
        return failed

    return failure


def _storage(status: int) -> httpx.HTTPStatusError:
    """The storage the build uploads the task's files to answering *status*."""
    request = httpx.Request('PUT', _UPLOAD)
    response = httpx.Response(status, request=request)
    return httpx.HTTPStatusError(f'{status} for {_UPLOAD}', request=request, response=response)


@pytest.mark.parametrize(
    ('failure', 'code', 'result', 'reason'),
    [
        (lambda sdk: sdk.BuildException('exit 1'), 1, 'FAIL', f'{_REQUESTED}: exit 1'),
        (_busy, 2, 'INCONCLUSIVE', f'E2B failed: {_BUSY}'),
        (
            _rate_limited,
            2,
            'INCONCLUSIVE',
            f'E2B failed: {_LIMITED} No place got free in 0 minutes. {places._FEWER}',
        ),
        (
            lambda sdk: ConnectionError('no route to host'),
            2,
            'INCONCLUSIVE',
            'E2B failed: no route to host',
        ),
        (
            _upload_failed(httpx.ConnectError('Connection refused')),
            2,
            'INCONCLUSIVE',
            f'{_UPLOAD_FAILED} Connection refused',
        ),
        (_upload_failed(_storage(503)), 2, 'INCONCLUSIVE', f'{_UPLOAD_FAILED} 503 for {_UPLOAD}'),
        (_upload_failed(_storage(403)), 2, 'INCONCLUSIVE', f'{_UPLOAD_FAILED} 403 for {_UPLOAD}'),
    ],
    ids=[
        'Dockerfile error',
        'E2B answers 503',
        'E2B answers 429',
        'E2B unreachable',
        'upload storage unreachable',
        'upload storage answers 503',
        'upload storage answers 403',
    ],
)
def test_a_build_that_stops_fails_the_check_only_when_the_task_is_at_fault(
    e2b: E2B,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failure: Callable[[ModuleType], Exception],
    code: int,
    result: str,
    reason: str,
) -> None:
    """Either way the build log keeps what E2B printed before the build stopped, unless it
    refused the build, a log an earlier check left is gone, so none is read as this check's,
    and the template the build started is deleted."""
    monkeypatch.setattr(places, '_HOPELESS_S', 0)
    logs = check_logs(tmp_path)
    logs.mkdir(parents=True)
    (logs / 'reference-grade.log').write_text('Score 1.0: an earlier check\n')
    Template.log = ['Step 1/1 : FROM python']
    Template.failure = failure(sys.modules['e2b'])

    assert check_command(monkeypatch, tmp_path) == code

    out = capsys.readouterr().out.splitlines()
    assert out[:2] == [f'task: {result}  image not built', f'  image: not built: {reason}']
    assert not e2b.boxes and len(e2b.deleted_templates) == 1
    assert sorted(path.name for path in logs.iterdir()) == ['build.log']
    printed = '' if failure is _rate_limited else 'Step 1/1 : FROM python\n'
    assert (logs / 'build.log').read_text() == f'{printed}No image was built: {reason}\n'


def test_a_task_e2b_refuses_before_its_build_fails_and_starts_nothing(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Its agent and verifier timeouts add up past an E2B sandbox's lifetime."""
    assert check_command(monkeypatch, tmp_path, extra='[agent]\ntimeout_sec = 86400\n') == 1

    first, image = capsys.readouterr().out.splitlines()[:2]
    refusal = 'Task task gives its agent 86400 s and its verifier 600 s'
    assert first == 'task: FAIL  image not built'
    assert image.startswith(f'  image: not built: {refusal}')
    assert not Template.builds and not e2b.boxes and not e2b.deleted_templates
    built = (check_logs(tmp_path) / 'build.log').read_text()
    assert built.startswith(f'No image was built: {refusal}')


@pytest.mark.parametrize(
    ('status', 'code', 'result'),
    [(401, 1, 'FAIL'), (403, 1, 'FAIL'), (404, 1, 'FAIL'), (429, 2, 'INCONCLUSIVE')],
)
def test_an_image_its_registry_does_not_have_fails_the_check_and_a_rate_limit_does_not(
    e2b: E2B,
    registry: Registry,
    status: int,
    code: int,
    result: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Docker Hub answers 401 for a repository it does not have, as for a private one, GHCR
    403, and a missing tag gets 404: the task's to fix. Its rate limit is the registry
    failing."""
    registry.refuse = status

    assert check_command(monkeypatch, tmp_path) == code

    first = capsys.readouterr().out.splitlines()[0]
    assert first == f'task: {result}  image not built'
    assert not Template.builds and not e2b.boxes


def test_an_error_that_is_neither_the_task_nor_e2b_failing_stops_the_check(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Such an error is a bug in the check, so it is reported as one, not as a result."""
    Template.failure = RuntimeError('a bug')

    assert check_command(monkeypatch, tmp_path) == 2

    out, err = capsys.readouterr()
    assert 'Error: a bug' in err and 'image not built' not in out
    assert not e2b.boxes and len(e2b.deleted_templates) == 1
