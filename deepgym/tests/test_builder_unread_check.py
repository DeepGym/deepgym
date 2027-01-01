"""A coding CLI ends a command after a while, and the check that it asked for goes on. Its report is
for whoever asks next for the same, and for whoever asked meanwhile."""

import functools
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest

from deepgym.factory.builder_gate import GateNotRunError
from deepgym.factory.builder_preview import PREVIEW_DIR, preview_channel, request_preview
from deepgym.factory.builder_prompt import _REPAIRING
from deepgym.factory.builder_steps import _GUIDE
from deepgym.models import RunResult
from deepgym.qa import QACheck, QAReport
from tests.build_records import WAIT_SECONDS, until
from tests.test_builder_preview import gym, pytestmark

__all__ = ['gym', 'pytestmark']  # Bound here so pytest finds them.
REFUSED = "Preview requires the build backend 'docker'"
GOES_ON = (
    'If this command is stopped before it is done, the check goes on. Run the same command again '
    'for its report: you get it if the gym and SOURCE.md are as they were when the check began.'
)


class _Gate:
    """A stand-in for the gate that counts its checks. Each report says which one it is of."""

    def __init__(self, *ends: Exception | None) -> None:
        self.checks = 0
        self.ends = list(ends)
        """What the first checks end with, in place of a report."""
        self.may_end = threading.Event()
        self.may_end.set()

    def __call__(self, copy: Path, *, source_note: Path) -> QAReport:
        self.checks += 1
        said = f'check {self.checks}'
        assert self.may_end.wait(WAIT_SECONDS)
        if self.ends and (error := self.ends.pop(0)):
            raise error
        (copy / 'control_of_the_gate.py').touch()
        run = RunResult(
            **{'score': 0.0, 'passed': False, 'output': said, 'stderr': '', 'exit_code': 0},
            **{'execution_time_ms': 1, 'sandbox_id': ''},
        )
        check = QACheck(name='controls', status='pass', details=said, graded={'wrong.py': run})
        return QAReport(environment=copy.name, checks=[check])


def _asked(channel: str, gym: Path, mode: str = 'docker') -> str:
    """Which check the answer is of, or why there is none."""
    try:
        report, listed = request_preview(Path(channel), gym, mode)
    except ValueError as error:
        return str(error)
    said = report.checks[0].details
    assert f'wrong.py: score 0, no case reported: {said}\n' in listed
    return said


@contextmanager
def _turn(channel: str) -> Iterator[None]:
    """Have the turn, as a command does that waits for its check."""
    import fcntl

    with Path(channel, 'reply').open('rb') as reply:
        fcntl.flock(reply, fcntl.LOCK_EX)
        yield


def _cut_off(channel: str, gym: Path, waited: str = '') -> None:
    """Ask as a command that ends before its answer is there, and that has *waited* for its turn."""
    token, request = uuid4().hex, Path(channel, 'request')
    request.unlink(missing_ok=True)
    request.symlink_to(f'{token}/docker/{gym.name}{waited}')
    until(lambda: Path(channel, 'reply').read_bytes().startswith(token.encode()))


@pytest.fixture
def waiting(monkeypatch: pytest.MonkeyPatch) -> threading.Semaphore:
    """Released by each command that has to wait for its turn."""
    import fcntl

    waiting, flock = threading.Semaphore(0), fcntl.flock

    def counted(file: object, how: int) -> None:
        try:
            flock(file, how)
        except BlockingIOError:
            if str(getattr(file, 'name', '')).endswith(f'/{PREVIEW_DIR}/reply'):
                waiting.release()
            raise

    monkeypatch.setattr('fcntl.flock', counted)
    return waiting


@pytest.mark.parametrize('stop', [signal.SIGTERM, signal.SIGKILL])
def test_who_asks_again_after_a_cut_gets_the_answer_of_the_first_check(
    tmp_path: Path, gym: Path, stop: signal.Signals
) -> None:
    gate = _Gate()
    gate.may_end.clear()
    with preview_channel(tmp_path, 'docker', gate=gate) as channel:
        env = {'DEEPGYM_BUILD_CHANNEL': channel, 'DEEPGYM_QA_DIR': str(tmp_path / 'qa')}
        qa = functools.partial(
            subprocess.Popen,
            env={**os.environ, **env},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        command = [sys.executable, '-m', 'deepgym', 'qa', str(gym), '--mode', 'docker']
        with qa(command) as first:
            until(lambda: gate.checks)
            first.send_signal(stop)
            assert GOES_ON in first.communicate(timeout=WAIT_SECONDS)[1]
        assert first.returncode == -stop
        request = Path(channel, 'request')
        request.unlink()
        with qa([*command, '--json']) as second:
            until(request.is_symlink)  # It asks while the first check still runs.
            gate.may_end.set()
            out, err = second.communicate(timeout=WAIT_SECONDS)
        assert json.loads(out)[0]['checks'][0]['details'] == 'check 1'
        assert GOES_ON not in err  # Who reads both as one reads JSON.
        assert gate.checks == 1
        assert _asked(channel, gym) == 'check 2'  # The first one has been read.


@pytest.mark.parametrize('guide', [_GUIDE, _REPAIRING], ids=['a new gym', 'a repair'])
def test_the_guide_says_the_same(guide: Path) -> None:
    assert GOES_ON in ' '.join(guide.read_text(encoding='utf-8').replace('`', '').split())


def test_a_second_check_that_says_the_same_waits_to_be_read_too(tmp_path: Path, gym: Path) -> None:
    same = QAReport(environment='task', checks=[])
    gate = Mock(side_effect=lambda *_, **__: same.model_copy())
    with preview_channel(tmp_path, 'docker', gate=gate) as channel:
        request_preview(Path(channel), gym, 'docker')
        _cut_off(channel, gym)
        request_preview(Path(channel), gym, 'docker')
    assert gate.call_count == 2


def test_an_answer_waits_until_somebody_reads_it(tmp_path: Path, gym: Path) -> None:
    with preview_channel(tmp_path, 'docker', gate=_Gate()) as channel:
        for _ in range(3):
            _cut_off(channel, gym)
        assert _asked(channel, gym, 'local') == REFUSED
        os.utime(gym / 'task.md', (1, 1))  # Only what the files hold counts.
        (gym / '.claude/.cc-writes').mkdir(parents=True)  # As Claude Code leaves it.
        assert _asked(channel, gym) == 'check 1'
        assert [_asked(channel, gym), _asked(channel, gym)] == ['check 2', 'check 3']


def test_a_command_that_ends_while_it_reads_has_not_read(
    tmp_path: Path, gym: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with preview_channel(tmp_path, 'docker', gate=_Gate()) as channel:
        with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
            patch.setattr('json.load', Mock(side_effect=KeyboardInterrupt))
            request_preview(Path(channel), gym, 'docker')
        assert _asked(channel, gym) == 'check 1'


@pytest.mark.parametrize(
    ('text', 'mode', 'others', 'later'),
    [
        ('the task', 'docker', 'check 1', 'check 2'),
        ('the task', 'local', REFUSED, 'check 2'),
        ('new', 'docker', 'check 2', 'check 3'),
    ],
)
def test_who_asks_during_a_check_gets_its_report_if_the_files_are_the_same(
    tmp_path: Path,
    gym: Path,
    waiting: threading.Semaphore,
    text: str,
    mode: str,
    others: str,
    later: str,
) -> None:
    gate = _Gate()
    gate.may_end.clear()
    with ThreadPoolExecutor() as pool, preview_channel(tmp_path, 'docker', gate=gate) as channel:
        asked = [pool.submit(_asked, channel, gym)]
        until(lambda: gate.checks)
        (gym / 'task.md').write_text(text)
        asked += [pool.submit(_asked, channel, gym, mode) for _ in range(2)]
        assert all(waiting.acquire(timeout=WAIT_SECONDS) for _ in range(2))
        gate.may_end.set()
        answers = [answer.result(WAIT_SECONDS) for answer in asked]
        assert answers == ['check 1', others, others]
        assert _asked(channel, gym) == later


def test_who_is_refused_meanwhile_takes_no_report_away(
    tmp_path: Path, gym: Path, waiting: threading.Semaphore
) -> None:
    gate = _Gate()
    with ThreadPoolExecutor() as pool, preview_channel(tmp_path, 'docker', gate=gate) as channel:
        request = Path(channel, 'request')
        assert _asked(channel, gym) == 'check 1'
        gate.may_end.clear()
        with _turn(channel):  # Of a command that is cut off while its check runs.
            request.unlink()
            request.symlink_to(f'{uuid4().hex}/docker/{gym.name}')
            until(lambda: gate.checks == 2)
            request.unlink()
            second = pool.submit(_asked, channel, gym, 'local')
            assert waiting.acquire(timeout=WAIT_SECONDS)
        until(request.is_symlink)
        gate.may_end.set()
        assert second.result(WAIT_SECONDS) == REFUSED
        assert _asked(channel, gym) == 'check 2'


@pytest.mark.parametrize('waits', [False, True])
def test_a_folder_that_was_replaced_meanwhile_takes_no_report_away(
    tmp_path: Path, gym: Path, waiting: threading.Semaphore, waits: bool
) -> None:
    gate = _Gate()
    with ThreadPoolExecutor() as pool, preview_channel(tmp_path, 'docker', gate=gate) as channel:
        assert _asked(channel, gym) == 'check 1'
        gate.may_end.clear()
        (gym / 'task.md').write_text('new')
        with _turn(channel) if waits else nullcontext():
            first = pool.submit(_asked, channel, gym)
            assert not waits or waiting.acquire(timeout=WAIT_SECONDS)
        until(lambda: gate.checks == 2)
        shutil.copytree(gym, tmp_path / 'copy')
        gym.rename(tmp_path / 'before')
        (tmp_path / 'copy').rename(gym)
        gate.may_end.set()
        assert first.result(WAIT_SECONDS) == 'Preview directory was replaced: task'
        assert _asked(channel, gym) == 'check 2'


@pytest.mark.parametrize(
    'change',
    [
        lambda gym: (gym / 'task.md').write_text('the tasK'),
        lambda gym: (gym / 'task.md').chmod(0o700),
        lambda gym: (gym / 'task.md').unlink(),
        lambda gym: (gym / '.hidden').touch(),
        lambda gym: (gym / 'folder').mkdir(),
        lambda gym: (gym / 'task.md').rename(gym / 'task.txt'),
        lambda gym: (gym / '../../SOURCE.md').write_text('other evidence'),
        lambda gym: (gym / '../../SOURCE.md').unlink(),
    ],
)
def test_what_has_changed_is_checked(
    tmp_path: Path, gym: Path, change: Callable[[Path], object]
) -> None:
    with preview_channel(tmp_path, 'docker', gate=_Gate()) as channel:
        _cut_off(channel, gym)
        change(gym)
        assert _asked(channel, gym) == 'check 2'


@pytest.mark.parametrize(
    ('ask', 'ends'), [(_asked, []), (_cut_off, []), (_cut_off, [None, OSError()])]
)
def test_what_was_changed_back_is_checked_again(
    tmp_path: Path, gym: Path, ask: Callable[[str, Path], object], ends: list[Exception | None]
) -> None:
    with preview_channel(tmp_path, 'docker', gate=_Gate(*ends)) as channel:
        _cut_off(channel, gym)
        (gym / 'task.md').write_text('another task')
        ask(channel, gym)
        (gym / 'task.md').write_text('the task')
        assert _asked(channel, gym) == 'check 3'


def test_another_gym_is_checked(tmp_path: Path, gym: Path) -> None:
    with preview_channel(tmp_path, 'docker', gate=_Gate()) as channel:
        _cut_off(channel, gym)
        assert _asked(channel, gym.rename(gym.with_name('other'))) == 'check 2'


@pytest.mark.parametrize('error', [GateNotRunError('no sandbox'), ValueError('no gym')])
def test_a_check_that_did_not_come_to_a_report_is_made_again(
    tmp_path: Path, gym: Path, error: Exception
) -> None:
    with preview_channel(tmp_path, 'docker', gate=_Gate(error)) as channel:
        _cut_off(channel, gym)
        assert _asked(channel, gym) == 'check 2'
