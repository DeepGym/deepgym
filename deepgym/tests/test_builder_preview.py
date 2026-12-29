"""Check the headless preview channel with an in-process QA backend stand-in."""

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import pytest

from deepgym.factory.builder_preview import preview_channel, request_preview
from deepgym.qa import QACheck, QAReport
from tests.build_records import WAIT_SECONDS

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='QA preview uses POSIX directory fds')


@pytest.fixture
def gym(tmp_path: Path) -> Path:
    gym = tmp_path / 'envs' / 'task'
    gym.mkdir(parents=True)
    (gym / 'task.md').write_text('the task')
    (tmp_path / 'SOURCE.md').write_text('historical evidence')
    return gym


def test_preview_uses_pinned_backend_and_private_input(
    tmp_path: Path, gym: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def grade(copy: Path, *, source_note: Path, **build: object) -> QAReport:
        assert copy.name == gym.name and not copy.is_relative_to(tmp_path)
        assert (copy / 'task.md').read_text() == 'the task'
        assert source_note.read_text() == 'historical evidence'
        # As the build's own gate gets them.
        assert build == {'mode': 'docker', 'fix': True, 'repo': tmp_path, 'image': 'mine'}
        return QAReport(
            environment=gym.name,
            checks=[QACheck(name='reference_passes', status='pass', details='1.0')],
        )

    monkeypatch.setattr('deepgym.factory.builder_preview.gate_build', grade)
    with preview_channel(tmp_path, 'docker', fix=True, repo=tmp_path, image='mine') as location:
        channel = Path(location)
        with ThreadPoolExecutor(2) as pool:
            requests = [pool.submit(request_preview, channel, gym, 'docker') for _ in range(2)]
            answers = [f.result() for f in requests]
        assert all(r.environment == 'task' and r.passed for r, _ in answers)
        assert [listed for _, listed in answers] == ['', '']  # The stand-in graded no answer.
        with pytest.raises(ValueError, match='build backend'):
            request_preview(channel, gym, 'local')
        with pytest.raises(ValueError, match='direct child'):
            request_preview(channel, tmp_path, 'docker')
        with pytest.raises(ValueError, match='direct child'):
            request_preview(channel, gym / '..' / 'task', 'docker')
    with pytest.raises(ValueError, match='session has ended'):
        request_preview(channel, gym, 'docker')


@pytest.mark.parametrize(
    ('mode', 'error'),
    [
        ('local', '--unsafe-local-qa'),
        ('auto', 'explicit QA backend'),
        ('typo', 'explicit QA backend'),
    ],
)
def test_preview_python_api_refuses_implicit_host_execution(
    tmp_path: Path, mode: str, error: str
) -> None:
    with pytest.raises(ValueError, match=error), preview_channel(tmp_path, mode):
        pytest.fail('Preview opened without consent')
    assert not (tmp_path / '.deepgym-preview').exists()


def test_preview_rejects_linked_inputs_and_replaced_parent(tmp_path: Path, gym: Path) -> None:
    target = tmp_path / 'outside'
    target.write_text('private')
    with preview_channel(tmp_path, 'docker') as location:
        channel = Path(location)
        (gym / 'linked').symlink_to(target)
        with pytest.raises(ValueError):
            request_preview(channel, gym, 'docker')
        gym.parent.rename(tmp_path / 'original')
        gym.mkdir(parents=True)
        with pytest.raises(ValueError, match='replaced'):
            request_preview(channel, gym, 'docker')


def test_ctrl_c_does_not_wait_for_a_gym_that_is_being_checked(tmp_path: Path, gym: Path) -> None:
    checks, test_is_over = threading.Event(), threading.Event()
    waited = []

    def grade(*_: object, **__: object) -> QAReport:
        checks.set()
        waited.append(not test_is_over.wait(WAIT_SECONDS))
        return QAReport(environment=gym.name)

    with pytest.raises(KeyboardInterrupt), preview_channel(tmp_path, 'docker', gate=grade) as at:
        (Path(at) / 'request').symlink_to(f'{uuid4().hex}/docker/{gym.name}')
        assert checks.wait(WAIT_SECONDS)
        raise KeyboardInterrupt

    assert not waited
    test_is_over.set()


def test_preview_never_writes_a_replaced_reply(tmp_path: Path, gym: Path) -> None:
    outside = tmp_path / 'outside'
    outside.write_text('keep me')
    with preview_channel(tmp_path, 'docker') as location:
        channel = Path(location)
        (channel / 'reply').unlink()
        (channel / 'reply').symlink_to(outside)
        with pytest.raises(ValueError, match='session has ended'):
            request_preview(channel, gym, 'docker')
    assert outside.read_text() == 'keep me'
