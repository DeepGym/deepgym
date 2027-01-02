"""What the CLI supervisor keeps of a run whose work filled the sandbox's disk, and that the room
it sets aside for this neither stops nor shortens any other run."""

import ctypes
import errno
import json
import sys
from pathlib import Path

import pytest

from deepgym import _cli_worker
from tests import test_cli_relay_supervisor as stand_ins
from tests.test_cli_protect_linux import _install, _root, _supervise, sandbox_root  # noqa: F401

_FILL = """
import json, os
def fill(most):
    with open('work', 'wb', buffering=0) as work:
        for size in (1 << 20, 4096, 1):
            try:
                while os.fstat(work.fileno()).st_size + size <= most:
                    work.write(b'w' * size)
            except OSError:
                pass
        return os.fstat(work.fileno()).st_size
"""
# The disk stays full, and the last event is longer than what a full disk has left by chance.
_FULL_AT_THE_END = f"""{_FILL}
fill(1 << 40)
print(json.dumps({{'type': 'result', 'result': 'x' * 300_000}}), flush=True)
"""
_MOST_OF_A_SMALL_DISK = f"""{_FILL}
print(fill(150 << 20))
"""
# The supervisor looks at the length every 0.02 s while the CLI runs.
_LONG = f"""
import sys, time
def say(lines):
    for _ in range(lines):
        sys.stdout.write('x' * ((1 << 20) - 1) + '\\n')
    sys.stdout.flush()
say({_cli_worker.OUTPUT_ROOM_BYTES >> 20} + 4)
time.sleep(1)
say(4)
"""


@pytest.fixture
def disk(sandbox_root: Path, request: pytest.FixtureRequest):  # noqa: F811
    """A folder only root can change on a file system of its own, mounted as the test's
    parameter says, with a `claude` in it that is a Python."""
    _root('mount', *request.param, 'deepgym-test', str(sandbox_root))
    try:
        _root('chmod', '755', str(sandbox_root))
        _install(sandbox_root, 'bin/claude')
        yield sandbox_root
    finally:
        _root('umount', '--lazy', str(sandbox_root))


_SMALL = ('-t', 'tmpfs', '-o', 'size=200m')
_NO_FALLOCATE = ('-t', 'ramfs')


@pytest.mark.parametrize('disk', [_SMALL], indirect=True)
def test_a_full_disk_cuts_neither_the_last_event_nor_the_status(disk: Path) -> None:
    status, output = _supervise(disk, 'claude', 'anthropic', _FULL_AT_THE_END)
    assert (status['exit_code'], status['stop_reason'], status.get('error')) == (0, None, None)
    assert json.loads(output) == {'type': 'result', 'result': 'x' * 300_000}


@pytest.mark.parametrize('disk', [_SMALL], indirect=True)
def test_a_small_disk_is_left_to_the_work_of_the_run(disk: Path) -> None:
    status, output = _supervise(disk, 'claude', 'anthropic', _MOST_OF_A_SMALL_DISK)
    assert (status['exit_code'], int(output)) == (0, 150 << 20)
    # Room was set aside all the same.
    assert int(_root('stat', '-c', '%b', str(disk / 'run' / 'output'))) * 512 > 5 << 20


@pytest.mark.parametrize('disk', [_NO_FALLOCATE], indirect=True)
def test_a_file_system_that_sets_no_room_aside_runs_the_cli_as_ever(disk: Path) -> None:
    status, output = _supervise(disk, 'claude', 'anthropic', "print('ran')")
    assert (status['exit_code'], status.get('error'), output) == (0, None, 'ran\n')


@pytest.mark.parametrize('disk', [('-t', 'tmpfs', '-o', 'size=2g')], indirect=True)
def test_a_stream_longer_than_the_room_set_aside_is_kept_whole(disk: Path) -> None:
    status, output = _supervise(disk, 'claude', 'anthropic', _LONG)
    assert (status['exit_code'], status['stop_reason']) == (0, None)
    assert len(output) == _cli_worker.OUTPUT_ROOM_BYTES + (8 << 20)


# What a root agent can do to the status file that waits in the run's folder.
_STATUS = """
from pathlib import Path
(waits,) = Path('../run').glob('status*')
"""


def test_the_status_appears_whole_in_the_room_set_aside(sandbox_root: Path) -> None:  # noqa: F811
    _install(sandbox_root, 'bin/claude')
    says = f'{_STATUS}print(waits.stat().st_ino, waits.name)'
    status, output = _supervise(sandbox_root, 'claude', 'anthropic', says, root=True)
    inode, name = output.split()
    assert status['exit_code'] == 0
    assert _root('stat', '-c', '%i', str(sandbox_root / 'run' / 'status.json')).strip() == inode
    assert name not in ('status.json', 'status.tmp')  # not read too soon, nor cleared up as a *.tmp


def test_a_root_agent_that_deletes_the_waiting_status_still_gets_one(
    sandbox_root: Path,  # noqa: F811
) -> None:
    _install(sandbox_root, 'bin/claude')
    deletes = f"{_STATUS}waits.unlink(); print('ran')"
    status, output = _supervise(sandbox_root, 'claude', 'anthropic', deletes, root=True)
    assert (status['exit_code'], status.get('error'), output) == (0, None, 'ran\n')


def test_a_disk_that_is_full_before_the_cli_starts_keeps_no_key(monkeypatch, tmp_path) -> None:
    write = Path.write_bytes

    def full(path: Path, data: bytes) -> int:
        if data:
            raise OSError(errno.ENOSPC, 'No space left on device')
        return write(path, data)

    monkeypatch.setattr(Path, 'write_bytes', full)
    seen = stand_ins._supervise(monkeypatch, tmp_path, {'argv': ['claude'], 'env': {}})
    assert (tmp_path / 'request.json').read_bytes() == b''
    assert (seen['status']['exit_code'], seen['status'].get('error')) == (0, None)


def _no_libc(name: str | None) -> None:
    raise OSError('Dynamic loading not supported')  # what a statically linked Python says


@pytest.mark.parametrize('python', ['without ctypes', 'static'])
def test_a_python_that_cannot_set_room_aside_does_without(
    monkeypatch, tmp_path: Path, python: str
) -> None:
    if python == 'static':
        monkeypatch.setattr(ctypes, 'CDLL', _no_libc)
    else:
        monkeypatch.setitem(sys.modules, 'ctypes', None)
    with (tmp_path / 'output').open('wb') as output:
        _cli_worker._set_aside(output)
    assert (tmp_path / 'output').stat().st_blocks == 0
