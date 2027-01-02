"""Processes that a CLI's commands leave are the supervisor's children in a VM. It reaps each one
that has ended while the CLI runs, and takes no exit code from those that it started itself. In a
process namespace of the CLI's own they are process 1's, which reaps them too."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepgym import _cli_worker

_linux = pytest.mark.skipif(sys.platform != 'linux', reason='Linux process adoption')
_LEAVES_50 = """
import os, time
from pathlib import Path

for _ in range(50):
    parent = os.fork()
    if not parent:
        os.fork()
        os._exit(0)
    os.waitpid(parent, 0)

def is_dead(child):
    try:
        return ') Z ' in Path(f'/proc/{child}/stat').read_text()
    except OSError:  # reaped since it was listed
        return False

def dead():
    children = Path(f'/proc/{os.getppid()}/task/{os.getppid()}/children').read_text().split()
    return sum(map(is_dead, children))

until = time.monotonic() + 10
while (left := dead()) and time.monotonic() < until:
    time.sleep(0.05)
print('dead:', left, flush=True)
"""


@_linux
@pytest.mark.parametrize(
    ('ends', 'exit_code'), [('raise SystemExit(7)', 7), ('os.kill(os.getpid(), 9)', -9)]
)
def test_what_a_command_left_is_reaped_while_the_cli_runs(
    tmp_path: Path, ends: str, exit_code: int
) -> None:
    config = {
        'provider': 'anthropic',
        'timeout': 60,
        'namespace': [],
        'vm_context': True,
        'prefix': [],
        'argv': [sys.executable, '-c', _LEAVES_50 + ends],
        'env': {},
        'cwd': str(tmp_path),
    }
    (tmp_path / 'request.json').write_text(json.dumps(config))
    worker = [sys.executable, '-I', _cli_worker.__file__, 'supervise', '.']  # a socket's short path
    subprocess.run(worker, cwd=tmp_path, check=True, timeout=10)
    until = time.monotonic() + 60
    while not (tmp_path / 'status.json').exists() and time.monotonic() < until:
        time.sleep(0.05)

    status = json.loads((tmp_path / 'status.json').read_text())
    assert status == {'exit_code': exit_code, 'stop_reason': None, 'tree_stopped': True}
    assert (tmp_path / 'output').read_text() == 'dead: 0\n'


def _under_process_1(command: str) -> subprocess.CompletedProcess:
    """Run *command* under it, without the namespace, for which a test has no right: the same call
    makes it the parent of what is left."""
    adopts = (
        'import os, sys; from deepgym._cli_worker import _adopt_descendants; '
        '_adopt_descendants(); os.execv(sys.executable, [sys.executable, *sys.argv[1:]])'
    )
    init = [sys.executable, '-c', adopts, '-I', _cli_worker.__file__, 'init']
    cli = [sys.executable, '-c', command]
    return subprocess.run([*init, *cli], capture_output=True, text=True, timeout=60)


@_linux
@pytest.mark.parametrize(
    ('ends', 'exit_code'), [('raise SystemExit(7)', 7), ('os.kill(os.getpid(), 9)', 137)]
)
def test_process_1_reaps_what_a_command_left(ends: str, exit_code: int) -> None:
    done = _under_process_1(_LEAVES_50 + ends)
    assert (done.stdout, done.stderr, done.returncode) == ('dead: 0\n', '', exit_code)


@_linux
@pytest.mark.parametrize('locale', [{}, {b'LC_ALL': b'C'}, {b'LANG': b'C.UTF-8'}])
def test_the_cli_gets_the_environment_as_it_is_under_process_1(locale: dict[bytes, bytes]) -> None:
    """Without a locale Python gives itself one, which would change what the commands print."""
    env = {b'PATH': b'/usr/bin:/bin', b'EMPTY': b'', b'BYTES': b'a=\xff\n b', **locale}
    command = ['/usr/bin/env', '--null']
    alone = subprocess.run(command, env=env, capture_output=True, check=True)
    under = subprocess.run(
        [sys.executable, '-I', _cli_worker.__file__, 'init', *command],
        env=env, capture_output=True, check=True, timeout=30,
    )  # fmt: skip
    assert (under.stdout, under.stderr) == (alone.stdout, alone.stderr)


@_linux
def test_process_1_ends_with_the_cli() -> None:
    """Although something still runs, such as a server of the agent's."""
    done = _under_process_1("""
import subprocess
quiet = subprocess.DEVNULL
print(subprocess.Popen(['/bin/sleep', '50'], stdout=quiet, stderr=quiet).pid)
""")
    server = int(done.stdout)
    assert Path(f'/proc/{server}/comm').read_text() == 'sleep\n'
    os.kill(server, signal.SIGKILL)


@_linux
def test_the_supervisors_own_process_keeps_its_exit_code() -> None:
    """Also if it ended first, and then it does not hide the others, nor one that got its number."""
    # Only a process of its own may wait for any child.
    command = """
import os, subprocess, sys
from deepgym._cli_worker import _reap_orphan

def ended(code):
    child = subprocess.Popen([sys.executable, '-c', f'raise SystemExit({code})'])
    os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
    return child

running = subprocess.Popen(['/bin/sleep', '30'])
ours, orphan = ended(3), ended(4)
assert [_reap_orphan(running, ours) for _ in range(3)] == [True, True, False]
assert ours.wait() == 3
try:
    os.waitpid(orphan.pid, os.WNOHANG)
except ChildProcessError:
    pass
else:
    raise AssertionError('The orphan is still there')
ours.pid = (later := ended(5)).pid
assert [_reap_orphan(running, ours) for _ in range(2)] == [True, False]
assert ours.returncode == 3
assert running.poll() is None
running.kill()
running.wait()
"""
    subprocess.run([sys.executable, '-c', command], check=True, timeout=30)


@_linux
def test_what_still_runs_stays() -> None:
    """Such as a server that the agent started, also one that is stopped for the moment."""
    command = """
import os, signal, subprocess
from deepgym._cli_worker import _reap_orphan

def starts(*signals):
    child = subprocess.Popen(['/bin/sleep', '30'])
    for sent, seen in signals:
        child.send_signal(sent)
        os.waitid(os.P_PID, child.pid, seen | os.WNOWAIT)
    return child

stop, go_on = (signal.SIGSTOP, os.WSTOPPED), (signal.SIGCONT, os.WCONTINUED)
left = [starts(), starts(stop), starts(stop, go_on)]
try:
    assert not any(_reap_orphan() for _ in range(5))
    assert [child.poll() for child in left] == [None] * 3
finally:
    for child in left:
        child.kill()
"""
    subprocess.run([sys.executable, '-c', command], check=True, timeout=20)


@pytest.mark.parametrize(
    ('vm_context', 'ended', 'looks', 'sleeps'),
    [(True, True, 5, 0), (True, False, 5, 5), (False, True, 0, 5)],
    ids=['one after the other', 'none', 'not our children'],
)
def test_dead_children_put_off_no_stop(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    vm_context: bool,
    ended: bool,
    looks: int,
    sleeps: int,
) -> None:
    """A command can leave them faster than they are reaped. The run's time limit still holds."""
    config = {'provider': 'anthropic', 'timeout': 5, 'namespace': [], 'vm_context': vm_context}
    config |= {'prefix': [], 'argv': ['claude'], 'env': {}, 'cwd': str(tmp_path)}
    (tmp_path / 'request.json').write_text(json.dumps(config))
    (tmp_path / 'port').write_text('12345')
    now, looked, slept = [0.0], [], []

    def look(*ours: object) -> bool:
        assert ours == (cli, bridge) and len(looked) < 9
        looked.append(ours)
        now[0] += ended
        return ended

    def clock() -> float:
        now[0] += 0.001  # so that a loop that does neither comes to an end too
        return now[0]

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += 1

    bridge, cli = (
        SimpleNamespace(pid=pid, poll=lambda: None, wait=lambda **kwargs: -9) for pid in (998, 999)
    )
    started = iter((bridge, cli))
    server = SimpleNamespace(
        serve_forever=lambda: None,
        shutdown=lambda: None,
        server_close=lambda: None,
        socket=SimpleNamespace(listen=lambda queue: None),
    )
    monkeypatch.setattr(_cli_worker.socketserver, 'ThreadingUnixStreamServer', lambda *args: server)
    monkeypatch.setattr(_cli_worker.subprocess, 'Popen', lambda *args, **kwargs: next(started))
    monkeypatch.setattr(_cli_worker.os, 'killpg', lambda *args: None)
    monkeypatch.setattr(_cli_worker.time, 'monotonic', clock)
    monkeypatch.setattr(_cli_worker.time, 'sleep', sleep)
    monkeypatch.setattr(_cli_worker, '_adopt_descendants', lambda: None)
    monkeypatch.setattr(_cli_worker, '_stop_descendants', lambda: None)
    monkeypatch.setattr(_cli_worker, '_reap_orphan', look)

    _cli_worker._supervise(tmp_path)

    status = json.loads((tmp_path / 'status.json').read_text())
    assert (status['stop_reason'], status.get('error')) == ('time_budget', None)
    assert (len(looked), len(slept)) == (looks, sleeps)
