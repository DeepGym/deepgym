"""What a stopped agent left in shared memory is removed before the final verifier runs."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepgym import _shared_memory
from deepgym.session import _standalone

AGENT, OTHER = 997, 0
# The headers Linux 6.1 writes in /proc/sysvipc (E2B's kernel), cut to the columns read
# here, in their places: the id is second, the owner's and creator's uids further on.
TABLES = {
    'shm': '       key      shmid perms                  size  cpid  lpid nattch   uid   gid  cuid',
    'msg': '       key      msqid perms      cbytes       qnum lspid lrpid   uid   gid  cuid',
    'sem': '       key      semid perms      nsems   uid   gid  cuid',
}


def _row(kind: str, ident: int, uid: int, cuid: int) -> str:
    """A row of *kind*'s table with id *ident*, owned by *uid* and created by *cuid*."""
    before_uid = TABLES[kind].split().index('uid') - 2
    return ' '.join(['0', str(ident), *['1'] * before_uid, str(uid), '0', str(cuid)])


@pytest.fixture
def shm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A /dev/shm stand-in where entries named ``other*`` belong to root, the rest to the
    agent: a test can't chown, so the helper's lstat says so."""

    def owned(path: str) -> SimpleNamespace:
        uid = OTHER if Path(path).name.startswith('other') else AGENT
        return SimpleNamespace(st_uid=uid, st_mode=os.lstat(path).st_mode)

    helper_os = SimpleNamespace(
        walk=os.walk, path=os.path, lstat=owned, unlink=os.unlink, rmdir=os.rmdir
    )
    monkeypatch.setattr(_shared_memory, 'os', helper_os)
    monkeypatch.setattr(_shared_memory, 'SHM_DIR', str(tmp_path / 'shm'))
    monkeypatch.setattr(_shared_memory, 'SYSVIPC_DIR', str(tmp_path / 'sysvipc'))
    (tmp_path / 'sysvipc').mkdir()
    return tmp_path / 'shm'


def test_the_agents_entries_go_and_others_stay(shm: Path, tmp_path: Path) -> None:
    (shm / 'hog' / 'deeper').mkdir(parents=True)
    (shm / 'hog' / 'deeper' / 'fill').write_bytes(b'x' * 64)
    (shm / 'top').write_bytes(b'x')
    (shm / 'other-service').write_bytes(b'kept')
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'kept').write_bytes(b'kept')
    (shm / 'link').symlink_to(outside, target_is_directory=True)

    _shared_memory.release(AGENT)

    assert sorted(path.name for path in shm.iterdir()) == ['other-service']
    assert (outside / 'kept').read_bytes() == b'kept'  # the link went, not what it names


def test_the_agents_system_v_objects_go(shm: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shm.mkdir()
    rows = {
        'shm': [_row('shm', 5, AGENT, AGENT), _row('shm', 6, OTHER, OTHER)],
        'msg': [_row('msg', 7, OTHER, AGENT)],  # handed on: its creator is still the agent
        'sem': [_row('sem', 8, AGENT, OTHER), _row('sem', 9, OTHER, OTHER)],
    }
    for kind, header in TABLES.items():
        (shm.parent / 'sysvipc' / kind).write_text('\n'.join([header, *rows[kind]]) + '\n')
    removed: list[list[str]] = []
    monkeypatch.setattr(
        _shared_memory.subprocess, 'run', lambda command, check: removed.append(command)
    )

    _shared_memory.release(AGENT)

    assert removed == [['ipcrm', '-m', '5'], ['ipcrm', '-q', '7'], ['ipcrm', '-s', '8']]


def test_nothing_left_runs_nothing(shm: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shm.mkdir()
    for kind, header in TABLES.items():
        (shm.parent / 'sysvipc' / kind).write_text(header + '\n')
    monkeypatch.setattr(_shared_memory.subprocess, 'run', pytest.fail)

    _shared_memory.release(AGENT)


def test_a_kernel_without_system_v_tables(shm: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shm.mkdir()
    monkeypatch.setattr(_shared_memory.subprocess, 'run', pytest.fail)

    _shared_memory.release(AGENT)


@pytest.mark.parametrize('uid', [0, -1])
def test_root_is_refused_before_anything_goes(shm: Path, uid: int) -> None:
    shm.mkdir()
    (shm / 'top').write_bytes(b'x')

    with pytest.raises(ValueError, match='root'):
        _shared_memory.release(uid)
    assert (shm / 'top').exists()


def test_the_stop_runs_it_standalone() -> None:
    refused = subprocess.run(
        ['sh', '-c', _standalone('_shared_memory.py', '0')], capture_output=True, text=True
    )

    assert refused.returncode == 1
    assert 'Refusing to release root' in refused.stderr
