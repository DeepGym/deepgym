"""A disk of its own that the agent filled while it worked. A verifier that fails for lack of space
there is the agent's judged 0 and says why. Any other failure, a disk that the agent need not have
filled, and one that sandboxes share stay without a verdict."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
from base64 import b64encode
from pathlib import Path

import pytest

from deepgym.models import Action, MultiTurnEnvironment, RunResult
from deepgym.sandbox import split_wrapped_output, wrap_stderr
from deepgym.sandboxes import TRUSTED_PATH, ExecResult
from deepgym.sandboxes.cli import CliContainer
from deepgym.session import SandboxBackend, Session
from tests.e2b_exec_support import open_e2b
from tests.test_cli_protect_linux import _root, sandbox_root  # noqa: F401
from tests.test_out_of_room import BASH
from tests.test_sandboxes import _USERS, FakeSandbox

_SETUP = 'echo the-setup'
_LEFT = '/tmp: 0 bytes and 900 inodes free'
_ERRORS = {
    'space': 'OSError: [Errno 28] No space left on device',
    'quota': 'OSError: [Errno 122] Disk quota exceeded',
}


class _Box(FakeSandbox):
    """A stand-in sandbox with a disk of its own. Each measurement of it for the verifier's user
    gives the next of *left*, and it is full once the setup or the verifier has run. The verifier
    says *said* and prints to stderr."""

    own_disk = True

    def __init__(self, *left: str | Exception | ExecResult, said: dict[str, object]) -> None:
        super().__init__(True, [_USERS])
        self.left = list(left)
        self._said = {'score': 0.0, 'passed': False, **said}
        self.stderr_folders: list[str] = []

    def exec(self, command: str, **kwargs: object) -> ExecResult:
        if 'def short_of_room' in command:
            assert ' user 16777216 256 /tmp /opt/deepgym-verifier' in command
            found = self.left.pop(0)
            if isinstance(found, Exception):
                raise found
            return found if isinstance(found, ExecResult) else ExecResult(0, found)
        if _SETUP in command:
            self.left = [_LEFT, _LEFT]
        if marker := re.search(r'deepgym-stderr-\w+', command):
            self.left = [_LEFT]
            self.stderr_folders += re.findall(r'(\S+) /dev/shm; do', command)
            stderr = b64encode(b'its own words').decode()
            code = 0 if self._said['passed'] else 2
            return ExecResult(code, f'{json.dumps(self._said)}\n\n{marker[0]} {stderr}')
        return super().exec(command, **kwargs)


def _crash(error: str, error_type: str = 'runtime_error') -> dict[str, object]:
    return {'details': f'Verifier error: {error}\nTraceback', 'error_type': error_type}


_OUT_OF_SPACE = _crash(_ERRORS['space'])


def _grade(box: _Box, *actions: Action, setup: str = '') -> RunResult:
    env = MultiTurnEnvironment(task='t', final_verifier_code='print(1)', setup_script=setup)
    with Session(env, SandboxBackend(box)) as session:
        session.start()
        for action in actions:
            session.step(action)
        session.reply('done')
        return session.score()


@pytest.mark.parametrize('error', _ERRORS.values(), ids=_ERRORS)
def test_a_verifier_that_fails_for_space_is_the_agents_0(error: str) -> None:
    result = _grade(_Box('', _LEFT, said=_crash(error)), BASH)
    assert (result.score, result.has_verdict) == (0.0, True)
    assert (result.error_type, result.stderr) == ('policy_sandbox_failure', 'its own words')
    for words in ('The disk was full when grading began', _LEFT, 'run this again', error):
        assert words in result.output


@pytest.mark.parametrize(
    ('left', 'actions'),
    [
        pytest.param([_LEFT, _LEFT], [BASH], id='full after the setup'),
        pytest.param([RuntimeError('lost'), _LEFT], [BASH], id='not measured after the setup'),
        pytest.param([ExecResult(1, ''), _LEFT], [BASH], id='the first measurement fails'),
        pytest.param(['', ''], [BASH], id='room when grading begins'),
        pytest.param(['', RuntimeError('lost')], [BASH], id='not measured when grading begins'),
        pytest.param(['', ExecResult(1, _LEFT)], [BASH], id='the second measurement fails'),
        pytest.param(['', _LEFT], [], id='only a reply'),
        pytest.param(['', _LEFT], [Action(action_type='done')], id='no action that is sent'),
    ],
)
def test_it_gives_no_verdict_where_the_agent_need_not_be_why(
    left: list[str | Exception | ExecResult], actions: list[Action]
) -> None:
    result = _grade(_Box(*left, said=_OUT_OF_SPACE), *actions)
    assert (result.has_verdict, result.error_type) == (False, 'runtime_error')


def test_a_setup_that_filled_the_disk_gives_no_verdict() -> None:
    assert not _grade(_Box('', _LEFT, said=_OUT_OF_SPACE), BASH, setup=_SETUP).has_verdict


def test_a_disk_that_sandboxes_share_is_not_measured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(_Box, 'own_disk')  # as in a sandbox class that does not know of it
    monkeypatch.setattr(SandboxBackend, '_left_for', lambda *_: pytest.fail('measured'))
    assert not _grade(_Box(said=_OUT_OF_SPACE), BASH).has_verdict


def test_a_backend_that_cannot_say_gives_no_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(SandboxBackend, 'disk_short')
    assert not _grade(_Box('', _LEFT, said=_OUT_OF_SPACE), BASH).has_verdict


def test_e2bs_sandboxes_have_a_disk_of_their_own_and_containers_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for sandbox, _ in open_e2b(monkeypatch, tmp_path):
        assert sandbox.own_disk
    assert not hasattr(CliContainer, 'own_disk')


@pytest.mark.parametrize(
    'said',
    [
        _crash('RuntimeError: the verifier is broken'),
        _crash('RuntimeError: OSError: [Errno 28] No space left on device'),
        _crash('OSError: [Errno 5] Input/output error'),
        _crash(_ERRORS['space'], 'provider_error'),
        _crash(_ERRORS['space'], 'judge_error'),
        _crash(_ERRORS['space'], 'setup_error'),
    ],
    ids=['own error', 'quotes it', 'another OSError', 'provider', 'judge', 'setup'],
)
def test_any_other_failure_on_a_full_disk_stays_as_it_is(said: dict[str, object]) -> None:
    result = _grade(_Box('', _LEFT, said=said), BASH)
    assert (result.has_verdict, result.error_type) == (False, said['error_type'])


def test_a_grade_on_a_full_disk_stays() -> None:
    box = _Box('', _LEFT, said={'score': 1.0, 'passed': True})
    assert _grade(box, BASH).score == 1.0
    assert box.stderr_folders == ['/opt/deepgym-verifier']  # which the agent can't enter


def test_a_single_run_keeps_its_stderr_where_the_image_says() -> None:
    assert wrap_stderr('true')[0].startswith(f'err=$(PATH={TRUSTED_PATH}; mktemp) && ')


@pytest.fixture
def small_disk(sandbox_root: Path):  # noqa: F811
    """A file system of 20 MB that anybody can write to."""
    _root('mount', '-t', 'tmpfs', '-o', 'size=20m,mode=1777', 'deepgym-test', str(sandbox_root))
    yield sandbox_root
    _root('umount', '--lazy', str(sandbox_root))


@pytest.mark.parametrize(
    ('left', 'stays'), [(1 << 20, True), ((1 << 20) - (64 << 10), False), (0, False)]
)
def test_stderr_goes_to_the_spare_folder_if_less_than_1_mb_is_left(
    small_disk: Path, tmp_path: Path, left: int, stays: bool
) -> None:
    spare, in_memory = tmp_path / 'spare', tmp_path / 'shm'
    spare.mkdir()
    in_memory.mkdir()
    filler = _fill(small_disk, left)

    place, stderr = _place_and_stderr(small_disk, spare, in_memory)

    assert (place, stderr) == (small_disk if stays else spare, 'said')
    assert not list(spare.iterdir())
    assert list(small_disk.iterdir()) == [filler]


@pytest.mark.parametrize('left', [0, 500 << 10])
@pytest.mark.parametrize('memory', ['has room', 'full', 'missing'])
def test_stderr_goes_to_memory_if_the_spare_folder_is_full_too(
    small_disk: Path, tmp_path: Path, memory: str, left: int
) -> None:
    """With no room there either, it stays in the usual folder, where a little may still fit."""
    spare, in_memory = small_disk / 'spare', tmp_path / 'shm'
    spare.mkdir()
    if memory == 'has room':
        in_memory.mkdir()
    elif memory == 'full':
        in_memory.symlink_to(small_disk)
    filler = _fill(small_disk, left)

    place, stderr = _place_and_stderr(small_disk, spare, in_memory)

    moved = memory == 'has room'
    assert (place, stderr) == (in_memory if moved else small_disk, 'said' if moved or left else '')
    assert not list(spare.iterdir())
    assert {*small_disk.iterdir()} == {spare, filler}
    assert not moved or not list(in_memory.iterdir())


def _fill(folder: Path, left: int) -> Path:
    """Fill the file system of *folder* but for *left* bytes."""
    filler = folder / 'filler'
    subprocess.run(['sh', '-c', f'cat /dev/zero > {filler}'], capture_output=True)
    os.truncate(filler, filler.stat().st_size - left)
    return filler


def _place_and_stderr(usual: Path, spare: Path, in_memory: Path) -> tuple[Path, str]:
    """Where a command has its stderr, with *in_memory* for /dev/shm, and what came back of it."""
    said = 'readlink /proc/self/fd/2; echo said >&2'
    wrapped, marker = wrap_stderr(f"sh -c '{said}'", str(spare))
    wrapped = wrapped.replace('/dev/shm', shlex.quote(str(in_memory)))
    ran = subprocess.run(
        ['sh', '-c', wrapped], capture_output=True, text=True, env={'TMPDIR': str(usual)}
    )
    assert ran.stderr == ''
    place, stderr = split_wrapped_output(ran.stdout, marker)
    return Path(place.strip()).parent, stderr.strip()
