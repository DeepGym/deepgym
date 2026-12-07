"""A restore readies the grader's empty work directory, or the declared artifacts' staging
folder, before it sends the agent's archive, and sends it where the unpack reads it
(``SandboxBackend.restore_workdir``, which a Windows session's grader and Harbor's grading
both restore with). So a grader that fails its preparation never has the archive."""

import re

import pytest

from deepgym.harbor.task import HARNESS_PATHS
from deepgym.sandboxes import ExecResult
from deepgym.session import SandboxBackend
from tests.test_harbor_isolation import _box, _inner


def _restored(artifacts: bool) -> list[tuple[str, str]]:
    """What a restore did, in order: ('exec', its command) and ('upload', where to)."""
    box = _box()
    backend = SandboxBackend(box, '/app', own_workdir=not artifacts, reserved=HARNESS_PATHS)
    events: list[tuple[str, str]] = []
    run, send = box.exec, box.upload

    def exec_(command: str, **kwargs: object) -> ExecResult:
        events.append(('exec', _inner(command)))
        return run(command, **kwargs)

    def upload(content: bytes, path: str) -> None:
        events.append(('upload', path))
        send(content, path)

    box.exec, box.upload = exec_, upload
    if artifacts:
        backend.restore_workdir(b'tgz', artifacts=[('/app/result', [])], artifact_workdir='/app')
    else:
        backend.restore_workdir(b'tgz')
    return events


@pytest.mark.parametrize(
    ('artifacts', 'prepare'),
    [(False, 'mkdir -p /app'), (True, 'install -d -m 700')],
    ids=['work directory', 'declared artifacts'],
)
def test_the_archive_goes_after_the_preparation_and_where_it_is_unpacked(
    artifacts: bool, prepare: str
) -> None:
    events = _restored(artifacts)
    (sent,) = [i for i, (kind, _) in enumerate(events) if kind == 'upload']
    prepared = next(i for i, (kind, text) in enumerate(events) if prepare in text)
    path, unpack = events[sent][1], events[sent + 1][1]  # what runs next unpacks it

    assert prepared < sent
    # The whole path: the artifacts' staging folder is a prefix of their archive's path.
    assert path.endswith('.tgz')
    assert re.search(rf'< {re.escape(path)}(?:\s|$)', unpack), (path, unpack)
