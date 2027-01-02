"""A sandbox the agent left with no room: a full disk or no free inodes, found where the
verifier would start. Once the agent acted that is its judged 0, not a run with no verdict."""

from __future__ import annotations

import errno
import os
import re
import subprocess
from types import SimpleNamespace

import pytest

from deepgym import _room, solution_runtime
from deepgym.exceptions import SandboxDiedError, SandboxError, VerifierError
from deepgym.models import Action, Environment, RunResult
from deepgym.sandboxes import ExecResult
from deepgym.session import SandboxBackend, Session, _standalone
from deepgym.session_env import as_session_env
from tests.test_sandboxes import _USERS, FakeSandbox

BASH = Action(action_type='bash', content='touch a')
LONG = Action(action_type='bash', content=f'echo {"a" * 40_000}')  # it goes into a file first
FULL = '/tmp: 0 bytes and 0 inodes free'


class _ProviderError(Exception):
    """The provider's own 5xx, as its file API answers a write to a full disk."""

    status_code = 500


class _Box(FakeSandbox):
    """A stand-in sandbox whose root measures *room* left (see deepgym._room), or fails to
    if *room* is an error. Its verifier prints *verdict* and the wrapper's marker if given,
    else nothing: it never ran. Its uploads for a verifier or a command fail with *upload*."""

    def __init__(
        self, room: str | Exception | ExecResult, upload: Exception | None = None, verdict: str = ''
    ) -> None:
        super().__init__(True, [_USERS])
        self._room, self._upload, self._verdict = room, upload, verdict
        self.room_checks = 0

    def exec(self, command: str, **kwargs: object) -> ExecResult:
        if 'def short_of_room' in command:
            assert ' root 16777216 256 ' in command  # root starts the verifier
            self.room_checks += 1
            if isinstance(self._room, Exception):
                raise self._room
            return self._room if isinstance(self._room, ExecResult) else ExecResult(0, self._room)
        marker = re.search(r'deepgym-stderr-\w+', command)
        if marker and self._verdict:
            return ExecResult(0, f'{self._verdict}\n\n{marker[0]} ')
        return super().exec(command, **kwargs)

    def upload(self, content: bytes, path: str) -> None:
        if self._upload and path.startswith(('/opt/deepgym-verifier', '/opt/deepgym-staging')):
            raise self._upload
        super().upload(content, path)


def _session(box: FakeSandbox) -> Session:
    env = as_session_env(Environment(task='t', verifier_code='return True\n'))
    return Session(env, SandboxBackend(box))


def _graded(box: FakeSandbox, actions: list[Action]) -> RunResult:
    with _session(box) as session:
        session.start()
        for action in actions:
            session.step(action)
        return session.score()


@pytest.mark.parametrize('upload', [None, _ProviderError('envd: 500')], ids=['start', 'upload'])
def test_a_verifier_that_cant_start_on_a_full_disk_is_the_agents_0(upload: Exception) -> None:
    # The stand-in's verifier prints nothing, not even the wrapper's marker: it never ran.
    result = _graded(_Box(FULL, upload), [BASH])

    assert (result.has_verdict, result.error_type) == (True, 'policy_sandbox_failure')
    assert result.score == 0.0 and FULL in result.output


@pytest.mark.parametrize('upload', [None, _ProviderError('envd: 500')], ids=['start', 'upload'])
def test_before_any_action_it_has_no_verdict(upload: Exception) -> None:
    with pytest.raises(VerifierError, match=FULL):
        _graded(_Box(FULL, upload), [])


def test_a_verifier_that_cant_start_with_room_left_is_ours() -> None:
    with pytest.raises(VerifierError):  # its output isn't a verdict: no verdict, as before
        _graded(_Box(''), [BASH])


def test_a_provider_fault_with_room_left_is_still_ours() -> None:
    result = _graded(_Box('', _ProviderError('envd: 500')), [BASH])

    assert (result.has_verdict, result.error_type) == (False, 'sandbox_error')


@pytest.mark.parametrize(
    'room',
    [ExecResult(1, 'Traceback: ' + FULL), ConnectionError('sandbox unreachable')],
    ids=['check-failed', 'check-unreachable'],
)
def test_a_room_check_that_fails_says_nothing(room: ExecResult | Exception) -> None:
    result = _graded(_Box(room, _ProviderError('envd: 500')), [BASH])

    assert (result.has_verdict, result.error_type) == (False, 'sandbox_error')


def test_a_verifier_that_ran_keeps_its_verdict_on_a_full_disk() -> None:
    box = _Box(FULL, verdict='{"score": 1.0, "passed": true}')

    result = _graded(box, [BASH])

    assert (result.has_verdict, result.score, box.room_checks) == (True, 1.0, 0)


@pytest.mark.parametrize(
    ('room', 'refused', 'said'),
    [
        (FULL, _ProviderError('envd: 500'), FULL),
        ('', SandboxError('no process left'), 'no process'),
    ],
)
def test_a_long_command_that_the_sandbox_cant_take_fails_alone(
    room: str, refused: Exception, said: str
) -> None:
    with _session(_Box(room, refused)) as session:
        session.start()
        seen = session.step(LONG).observation
        after = session.step(BASH).observation

    assert (seen.metadata['exit_code'], after.metadata['exit_code']) == (126, 0)
    assert said in seen.content


@pytest.mark.parametrize(
    ('lost', 'verdict'), [(_ProviderError('envd: 500'), False), (SandboxDiedError('stopped'), True)]
)
def test_a_long_command_ends_the_session_if_the_sandbox_is_lost(
    lost: Exception, verdict: bool
) -> None:
    with _session(_Box('', lost)) as session:
        session.start()
        with pytest.raises(type(lost)):
            session.step(LONG)

        assert session.score().has_verdict is verdict


def _disk(bfree: int, ffree: int, files: int = 1000) -> SimpleNamespace:
    """A statvfs answer: nothing is free to users but root's reserve (bavail 0)."""
    return SimpleNamespace(
        f_bfree=bfree, f_bavail=0, f_frsize=4096, f_ffree=ffree, f_favail=ffree, f_files=files
    )


@pytest.mark.parametrize(
    ('disk', 'short'),
    [
        (_disk(bfree=10, ffree=500), True),  # 40 KB left
        (_disk(bfree=10_000, ffree=5), True),  # no inodes
        (_disk(bfree=10_000, ffree=0, files=0), False),  # a file system with no inode count
        (_disk(bfree=10_000, ffree=500), False),  # root's reserve is room for root
    ],
)
def test_root_room_is_measured_as_root(
    monkeypatch: pytest.MonkeyPatch, disk: SimpleNamespace, short: bool
) -> None:
    monkeypatch.setattr(_room, 'os', SimpleNamespace(statvfs=lambda folder: disk))

    found = _room.short_of_room('/tmp', 16 << 20, 256, root=True)

    assert (found is not None) is short


def test_roots_reserve_is_no_room_for_other_users(monkeypatch: pytest.MonkeyPatch) -> None:
    disk = _disk(bfree=10_000, ffree=500)
    disk.f_favail = 0
    monkeypatch.setattr(_room, 'os', SimpleNamespace(statvfs=lambda folder: disk))

    found = _room.short_of_room('/tmp', 16 << 20, 256, root=False)

    assert found == '/tmp: 0 bytes and 0 inodes free'


def test_the_check_runs_standalone(tmp_path: os.PathLike) -> None:
    missing = os.path.join(tmp_path, 'missing')

    def check(*floors: int) -> subprocess.CompletedProcess[str]:
        command = _standalone('_room.py', 'root', *map(str, floors), missing, str(tmp_path))
        return subprocess.run(['sh', '-c', command], capture_output=True, text=True)

    assert (check(0, 0).returncode, check(0, 0).stdout) == (0, '')
    # A folder it can't measure is skipped; the others still count.
    short = check(1 << 62, 0)
    assert short.returncode == 0 and short.stdout.splitlines()[0].startswith(f'{tmp_path}: ')


def _no_usable_temp_folder(**_: object) -> str:
    """tempfile.mkdtemp on a full disk."""
    raise FileNotFoundError(errno.ENOENT, 'No usable temporary directory found')


@pytest.mark.parametrize(('floor', 'raised'), [(1 << 62, 'SandboxFullError'), (0, 'LaunchError')])
def test_a_runtime_with_no_usable_temp_folder(
    monkeypatch: pytest.MonkeyPatch, floor: int, raised: str
) -> None:
    """On a full disk tempfile gives up with ENOENT, not ENOSPC: the room left decides."""
    monkeypatch.setattr(solution_runtime.tempfile, 'mkdtemp', _no_usable_temp_folder)
    monkeypatch.setattr(solution_runtime, 'MIN_FREE_BYTES', floor)
    monkeypatch.setattr(solution_runtime, '_preflight_passed', False)

    with pytest.raises(BaseException) as caught:  # LaunchError isn't an Exception
        with solution_runtime._launching():
            solution_runtime._preflight()
    assert type(caught.value).__name__ == raised


@pytest.mark.parametrize('tmpdir', ['/var/scratch', None], ids=['TMPDIR', 'default'])
def test_no_usable_temp_folder_measures_the_one_tempfile_tried_first(
    monkeypatch: pytest.MonkeyPatch, tmpdir: str | None
) -> None:
    measured: list[str] = []

    def short(path: str) -> None:
        measured.append(path)
        raise solution_runtime.SandboxFullError('full')

    monkeypatch.setattr(solution_runtime.tempfile, 'mkdtemp', _no_usable_temp_folder)
    monkeypatch.setattr(solution_runtime, '_check_room', short)
    monkeypatch.setattr(solution_runtime, '_preflight_passed', False)
    if tmpdir is None:
        monkeypatch.delenv('TMPDIR', raising=False)
    else:
        monkeypatch.setenv('TMPDIR', tmpdir)

    with pytest.raises(BaseException, match='full'):
        solution_runtime._preflight()
    assert measured == [tmpdir or '/tmp']
