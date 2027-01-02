"""The host relay when the run's work filled the sandbox's disk: its requests and responses go
through a memory file system. While the disk has room, its requests take none of the memory. The
tests with a disk of their own need Linux and sudo."""

import errno
import json
import os
import re
import sys
from pathlib import Path

import pytest

from deepgym import _cli_relay_worker, cli_runtime
from deepgym.cli_host_login import HostRelay
from deepgym.cli_relay_poll import polling
from deepgym.exceptions import SandboxError
from deepgym.session import SandboxBackend, trusted
from tests.cli_relay_stand_ins import HOST_KEY
from tests.test_cli_protect_linux import _root, sandbox_root  # noqa: F401
from tests.test_cli_runtime import request
from tests.test_sandboxes import _USERS, FakeSandbox

# As root, on a run's folder: the handler is made, the disk fills, then *WORK* runs.
_RELAY = """
import json, os, subprocess, sys
from pathlib import Path
from deepgym import _cli_relay_worker as worker
run, limit, part = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
os.environ['PATH'] = os.environ['PATH'] if MOUNTS else '/nowhere'
worker.handler(run, {'paths': [], 'limit': limit})
relay, disk = run / 'relay', run.parent
if FULL:
    with (disk / 'work').open('wb', buffering=0) as work:
        for size in (1 << 20, 4096, 1):
            try:
                while work.write(b'w' * size) == size:
                    pass
            except OSError:
                pass
def polled(read=()):
    subprocess.run([sys.executable, '-c', part.replace("'READ'", ', '.join(map(repr, read))), run])
def holds():
    return sorted(path.name for path in [*relay.iterdir(), *run.glob('requests/*')])
say = lambda found: print(json.dumps(found), flush=True)
"""


@pytest.fixture
def disk(sandbox_root: Path):  # noqa: F811
    """A disk of 60 MB with a run's folder on it."""
    _root('mount', '-t', 'tmpfs', '-o', 'size=60m', 'deepgym-test', str(sandbox_root))
    _root('install', '-d', '-m', '700', str(sandbox_root / 'run'))
    yield sandbox_root
    _root('umount', '--recursive', '--lazy', str(sandbox_root))


def _relay(
    disk: Path, work: str, limit: int = 20 << 20, *, full: bool = True, mounts: bool = True
) -> list:
    script = _RELAY.replace('FULL', str(full)).replace('MOUNTS', str(mounts)) + work
    part = polling(64, 2 * limit, [], ['READ'], [])
    src = str(Path(__file__).parents[1] / 'src')
    said = _root('env', f'PYTHONPATH={src}', sys.executable, '-c', script, str(disk / 'run'),
                 str(limit), part)  # fmt: skip
    return [json.loads(line) for line in said.splitlines()]


def test_a_full_disk_holds_up_no_model_call(disk: Path) -> None:
    claimed, held, options = _relay(
        disk,
        """
worker._hand_over(relay / '0.request', b'q' * 3_000_000)
polled()
(relay / '0.0').write_bytes(b'r' * 3_000_000)
say(holds())
say(next(line for line in open('/proc/mounts') if f'{relay} ' in line).split()[3].split(','))
""",
    )
    assert claimed['claimed'] == [['0', 3_000_000]]
    assert held == ['0.0', '0.taken']
    assert {'mode=700', 'nosuid', 'nodev', 'noexec', 'size=20480k'} <= set(options)


def test_a_request_takes_no_memory_while_the_disk_has_room(
    disk: Path,
) -> None:
    claimed, held, _, left, *_ = _relay(
        disk,
        """
worker._hand_over(relay / '0.request', b'q' * 12_000_000)
polled()
say([(relay / '0.taken').is_symlink(), len((relay / '0.taken').read_bytes()), holds()])
polled(read=['0'])
say(holds())
""",
        full=False,
    )
    assert claimed['claimed'] == [['0', 12_000_000]]
    assert held == [True, 12_000_000, ['0', '0.taken']]
    assert left == []


def test_waiting_requests_leave_half_of_the_memory_to_responses(disk: Path) -> None:
    (held,) = _relay(
        disk,
        """
for number in range(8):
    try:
        worker._hand_over(relay / f'{number}.request', b'q' * 3_000_000)
    except OSError:
        pass
say(holds())
""",
    )
    assert held == ['0.request', '1.request', '2.request']


def test_requests_at_once_get_no_more_than_half_of_it_together(disk: Path) -> None:
    (held,) = _relay(
        disk,
        """
import threading, time
publish = worker._publish
def slowly(*given):
    time.sleep(0.2)
    publish(*given)
worker._publish = slowly
threading.excepthook = lambda refused: None
sent = [threading.Thread(target=worker._hand_over, args=(relay / f'{n}.request', b'q' * 3_000_000))
        for n in range(6)]
for thread in sent:
    thread.start()
for thread in sent:
    thread.join()
say(holds())
""",
    )
    assert len(held) == 3


@pytest.mark.parametrize(('limit', 'size'), [(5000, 100), (50, 50)])
def test_it_takes_a_tenth_of_the_memory_or_the_largest_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: int, size: int
) -> None:
    ran: list[list[str]] = []
    monkeypatch.setattr(_cli_relay_worker, '_memory', lambda: 1000)
    monkeypatch.setattr(
        _cli_relay_worker.subprocess, 'run', lambda command, **_: ran.append(command)
    )
    _cli_relay_worker._hold_in_memory(tmp_path, limit)
    assert f'size={size},' in ran[0][4]


def test_a_request_that_fits_nowhere_is_refused_and_takes_no_room(disk: Path) -> None:
    said = _relay(
        disk,
        """
for write, size in ((worker._hand_over, 12_000_000), (worker._publish, 30_000_000)):
    try:
        write(relay / '0.request', b'q' * size)
    except OSError as exc:
        say([exc.errno, holds()])
""",
    )
    assert said == [[28, []]] * 2


def test_a_sandbox_that_mounts_nothing_uses_its_disk(disk: Path) -> None:
    (said,) = _relay(
        disk,
        """
worker._hand_over(relay / '0.request', b'q' * 1000)
say([holds(), any(str(relay) in line for line in open('/proc/mounts'))])
""",
        full=False,
        mounts=False,
    )
    assert said == [['0', '0.request'], False]


def test_a_file_that_cannot_be_made_says_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(*_: object) -> None:
        raise OSError(errno.ENOSPC, 'No space left on device')

    monkeypatch.setattr(Path, 'write_bytes', full)
    with pytest.raises(OSError, match='No space left'):
        _cli_relay_worker._publish(tmp_path / '0.request', b'q')


@pytest.mark.parametrize(
    ('limit', 'found'), [('300000000\n', 300_000_000), ('max\n', None), (None, None)]
)
def test_a_containers_memory_is_its_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: str | None, found: int | None
) -> None:
    if limit:
        (tmp_path / 'memory.max').write_text(limit)
    monkeypatch.setattr(_cli_relay_worker, 'MEMORY_LIMITS', (str(tmp_path / 'memory.max'),))
    machine = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
    assert _cli_relay_worker._memory() == (found or machine)


def test_root_finds_mount_and_umount_in_trusted_folders_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The supervisor, which mounts, and the end of a run, which unmounts."""
    box = FakeSandbox(False, [_USERS])
    backend = SandboxBackend(box)
    cli_runtime._start(backend, '/opt/worker.py', '/opt/run', False)
    started, ending = box.commands[-1], _ending(monkeypatch)
    for command in (started, ending):
        assert command.startswith(trusted('').removesuffix("''"))
    assert 'supervise' in started and 'umount -l' in ending


def _ending(monkeypatch: pytest.MonkeyPatch) -> str:
    """The last command of a run with the relay."""
    box = FakeSandbox(False, [_USERS])

    def upload(content: bytes, path: str) -> None:
        if path.endswith('request.json'):
            raise SandboxError('lost')

    monkeypatch.setattr(box, 'upload', upload)
    relay = HostRelay('anthropic', 'http://127.0.0.1:1', {'x-api-key': HOST_KEY}, {}, (), None)
    with pytest.raises(SandboxError, match='lost'):
        SandboxBackend(box).run_cli(request(relay=relay, env={}), lambda event: None)
    (ending,) = (command for command in box.commands if 'rm -rf -- /opt/deepgym-staging' in command)
    return ending


def test_the_end_of_a_run_leaves_no_mount_behind(
    disk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real last command of a run, on a folder the handler mounted and a request on disk."""
    ending = re.sub(r'/opt/deepgym-staging/cli-\w+', str(disk / 'run'), _ending(monkeypatch))
    _relay(disk, "worker._hand_over(relay / '0.request', b'q' * 12_000_000)\n", full=False)
    assert str(disk / 'run/relay') in Path('/proc/mounts').read_text()

    _root('sh', '-c', ending)

    assert str(disk / 'run/relay') not in Path('/proc/mounts').read_text()
    assert list(disk.iterdir()) == []
