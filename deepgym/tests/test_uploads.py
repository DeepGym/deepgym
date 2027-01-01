"""Files that go into a sandbox in one go, and which of them go alone."""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import httpx
import pytest

from deepgym.exceptions import (
    ActionError,
    SandboxError,
    SandboxUnresponsiveError,
    VerifierError,
)
from deepgym.judge import JudgeJob, sandbox_uploads
from deepgym.models import Environment, MultiTurnEnvironment
from deepgym.sandbox import run_judge_in_sandbox
from deepgym.sandboxes import ExecResult, SandboxTimeoutError
from deepgym.sandboxes.uploads import PORTION_BYTES, File, upload_all
from deepgym.session import SandboxBackend, Session
from tests.e2b_exec_support import Client
from tests.local_box import local_box_backend
from tests.test_e2b_lost_calls import _FILES as _TWO_FILES
from tests.test_e2b_lost_calls import _Loses, e2b  # noqa: F401
from tests.test_sandboxes import _USERS, FakeSandbox

_FILES = {'a.txt': b'one\n', 'data/b.bin': bytes(range(256)), 'data/deep/er/.c': b'', 'd': b'four'}


class _Sent:
    """What was sent, in its order: a list for files that went together, a path for one alone.
    Files go together *times* times."""

    def __init__(self, times: int = 99) -> None:
        self.sent: list[list[str] | str] = []
        self._times = times

    def one(self, content: bytes, path: str) -> None:
        self.sent.append(path)

    def together(self, files: Sequence[File]) -> bool:
        self.sent.append([path for _, path in files])
        self._times -= 1
        return self._times >= 0


def _sent(files: list[File], times: int = 99) -> list[list[str] | str]:
    sent = _Sent(times)
    upload_all(files, sent.one, sent.together)
    return sent.sent


def test_files_go_together_in_portions() -> None:
    """Each counts as in a tar: blocks of 512 bytes for its content, and one more."""
    most = PORTION_BYTES // 512
    sizes = {'a': 512 * (most - 3), 'b': 1, 'c': 0, 'd': PORTION_BYTES, 'e': 1, 'f': 512}

    sent = _sent([(bytes(size), path) for path, size in sizes.items()])

    assert sent == [['a', 'b'], 'c', 'd', ['e', 'f']]


def test_the_names_of_a_portion_fit_on_a_command_line() -> None:
    """macOS takes 1 MB there, the environment included."""
    sent = _sent([(b'', f'{i:0100}') for i in range(5000)])

    assert sum(map(len, sent)) == 5000
    assert max(len(' '.join(portion)) for portion in sent) < 200_000


@pytest.mark.parametrize(
    'path',
    ['a"b', "a'b", 'a b', 'a\nb', 'a%22b', 'a\\b', 'a:b', '\u6587', 'a/', 'a//b', '/' + 'a' * 100],
)
def test_a_name_that_is_not_plain_goes_alone(path: str) -> None:
    """Others that can read it otherwise are between it and the sandbox's disk."""
    plain = ['/b/.c-d_e', 'F0', '/' + 'a' * 99]

    sent = _sent([(b'', name) for name in (*plain, path, *plain)])

    assert sent == [plain, path, plain]


def test_once_some_could_not_go_together_each_goes_alone() -> None:
    files = [(bytes(PORTION_BYTES // 2 - 1024), path) for path in 'abcdef']

    assert _sent(files, times=1) == [['a', 'b'], ['c', 'd'], 'c', 'd', 'e', 'f']


def test_without_a_way_to_send_them_together_each_goes_alone() -> None:
    sent = _Sent()
    upload_all([(b'', 'a'), (b'', 'b')], sent.one, None)
    assert sent.sent == ['a', 'b']


class _Box(FakeSandbox):
    """One that takes files together, if it *takes* them."""

    def __init__(self, takes: bool, users: tuple[str, str] = _USERS) -> None:
        super().__init__(True, [users])
        self.takes, self.requests = takes, []

    def upload_together(self, files: Sequence[File]) -> bool:
        self.requests.append([*files])
        return self.takes


@pytest.mark.parametrize('takes', [True, False])
def test_all_that_grades_an_answer_goes_in_one_request(takes: bool) -> None:
    files = {name: content.decode('latin-1') for name, content in _FILES.items()}
    env = Environment(task='t', verifier_code='return 1.0', support_files=files)
    job = JudgeJob.for_environment(env, 'x = 1')
    box = _Box(takes, ('useradd', '0 999 987 /usr/bin/python3 0 -cap_0'))

    with pytest.raises(VerifierError):  # It prints nothing there.
        run_judge_in_sandbox(box, job)

    assert box.requests == [sandbox_uploads(job)]
    assert box.uploads == ([] if takes else [path for _, path in sandbox_uploads(job)])


@pytest.mark.parametrize('ran', [True, False], ids=['the policy ran', 'it did not'])
def test_files_that_are_lost_twice_can_go_alone(
    e2b: tuple[object, Client],  # noqa: F811
    caplog: pytest.LogCaptureFixture,
    ran: bool,
) -> None:
    """A second daemon is as for one file."""
    box, client = e2b
    box.policy_ran = ran
    lost = _Loses(client, 'files', 2)

    assert box.upload_together(_TWO_FILES) is False
    assert lost.made == 2 and 'each goes alone' in caplog.text

    def replace(made: int) -> None:
        client.daemon += 1

    _Loses(client, 'files', 2, replace)
    with pytest.raises(SandboxError, match='E2B lost some files twice') as failed:
        box.upload_together(_TWO_FILES)
    assert isinstance(failed.value, SandboxUnresponsiveError) is ran


@pytest.mark.parametrize(('error', 'again'), [(httpx.ReadTimeout, False), (httpx.ReadError, True)])
def test_files_that_had_their_time_together_go_alone(
    e2b: tuple[object, Client],  # noqa: F811
    error: type[httpx.TransportError],
    again: bool,
) -> None:
    """Each of them has as much time then, so the line may be fast enough."""
    box, client = e2b
    lost = _Loses(client, 'files', 1, error=error('lost'))

    assert box.upload_together(_TWO_FILES) is again
    assert lost.made == 1 + again


def test_files_that_e2b_refuses_can_go_alone(
    e2b: tuple[object, Client],  # noqa: F811
) -> None:
    """Its daemon says what is wrong with one of them when that one comes alone."""
    box, client = e2b
    refused = type('InvalidArgumentException', (sys.modules['e2b'].SandboxException,), {})
    lost = _Loses(client, 'files', 1, error=refused('path is a directory: /tmp/y'))

    assert box.upload_together(_TWO_FILES) is False
    assert lost.made == 1


@pytest.mark.parametrize('takes', [True, False])
def test_an_episode_gets_its_files_with_one_command(takes: bool) -> None:
    env = MultiTurnEnvironment(task='t', files={**_FILES, 'text': 'caf\xe9', 'e f': 'alone'})
    backend = SandboxBackend(box := _Box(takes))
    before = len(box.commands)

    Session(env, backend).start()

    staged = [path for files in box.requests for _, path in files] + box.uploads
    commands = [command for command in box.commands[before:] if '/deepgym-staging/' in command]
    assert len(box.requests) == 1 and len(commands) == (2 if takes else 6)
    assert all(path in command for path, command in zip(staged[-len(commands) :], commands))


@pytest.fixture
def backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SandboxBackend:
    """A session's backend that writes below *tmp_path*/work, in a sandbox that takes files
    together."""
    backend, box = local_box_backend(tmp_path, monkeypatch)
    box.upload_together = lambda files: [box.upload(*file) for file in files] != []
    return backend


def test_the_files_of_an_episode_are_as_they_were_given(
    backend: SandboxBackend, tmp_path: Path
) -> None:
    (tmp_path / 'work/d').write_bytes(b'longer than what comes')
    files = [(content, path) for path, content in _FILES.items()]

    assert backend.write_together(files)

    work = tmp_path / 'work'
    written = {str(path.relative_to(work)): path for path in work.rglob('*') if path.is_file()}
    assert {name: path.read_bytes() for name, path in written.items()} == _FILES
    (usual := tmp_path / 'usual').touch()
    assert {path.stat().st_mode for path in written.values()} == {usual.stat().st_mode}
    assert not [*(tmp_path / 'staging').iterdir()]


@pytest.mark.parametrize(('sent', 'early'), [(0, 0), (-3600, 1), (3600, 1)])
def test_each_file_of_an_episode_is_newer_than_the_one_before(
    backend: SandboxBackend, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sent: int, early: int
) -> None:
    """None is older than the upload or newer than now, or not by much if the file that brings them
    says it was *sent* at another time. A file of another user keeps its time."""
    send = backend._sandbox.upload_together

    def sends(files: Sequence[File]) -> bool:
        done = send(files)
        os.utime(files[0][1], ns=(time.time_ns() + sent * 10**9,) * 2)
        return done

    monkeypatch.setattr(backend._sandbox, 'upload_together', sends)
    (tmp_path / 'work/null').symlink_to('/dev/null')
    names = ['calc', 'null', 'calc.in', *(str(n) for n in range(300, 0, -1))]
    began = time.time_ns()

    assert backend.write_together([(b'x', name) for name in names])

    written = [tmp_path / 'work' / name for name in names if name != 'null']
    times = [path.stat().st_mtime_ns for path in written]
    assert times == sorted({*times})
    assert began - early * 10**9 <= times[0] and times[-1] <= time.time_ns()


@pytest.mark.parametrize('fifo', [False, True])
def test_what_is_in_the_way_of_a_file_is_named(
    backend: SandboxBackend, tmp_path: Path, fifo: bool
) -> None:
    (tmp_path / 'work/data').mkdir()
    (os.mkfifo if fifo else os.mkdir)(tmp_path / 'work/data/b.bin')
    env = MultiTurnEnvironment(task='t', files=_FILES)

    with pytest.raises(ActionError, match='Failed to write data/b.bin: '):
        upload_all(
            [(content, path) for path, content in env.files.items()],
            lambda content, path: backend.write_file(path, content),
            backend.write_together,
        )


def test_each_file_gets_its_own_time_if_they_take_too_long_together(
    backend: SandboxBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    def late(command: str, timeout: float) -> ExecResult:
        raise SandboxTimeoutError(f'Command timed out after {timeout}s')

    monkeypatch.setattr(backend, 'exec_trusted', late)

    assert not backend.write_together([(b'', 'a'), (b'', 'b')])


def test_a_callers_own_backend_class_writes_each_file_itself() -> None:
    class Own(SandboxBackend):
        def write_file(self, path: str, content: bytes) -> None:
            written.append(path)

    written: list[str] = []

    Session(MultiTurnEnvironment(task='t', files=_FILES), Own(_Box(True))).start()

    assert written == [*_FILES]
