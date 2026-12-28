"""A local judge, and a local session's command, never outlive the process that ran them."""

import asyncio
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import deepgym
from deepgym import session, solution_runtime
from deepgym.judge import ALLOW_UNSANDBOXED_ENV, JudgeJob
from deepgym.process_groups import Held
from deepgym.sandbox import AsyncLocalExecutor, LocalExecutor
from deepgym.sandboxes import SandboxTimeoutError
from deepgym.session import LocalBackend

# Starts a child in its own process group, writes both pids to $PID_FILE, then hangs.
_HANGS = (
    'import os, subprocess, sys, time\n'
    'child = subprocess.Popen(["sleep", "600"])\n'
    'path = os.environ["PID_FILE"]\n'
    'open(path + ".tmp", "w").write(f"{os.getpid()} {child.pid}")\n'
    'os.replace(path + ".tmp", path)\n'
    'time.sleep(600)\n'
)
_SESSION_HANGS = (
    'sleep 600 & echo "$$ $!" > "$PID_FILE.tmp" && mv "$PID_FILE.tmp" "$PID_FILE"; wait'
)
_HOST = """\
import asyncio, os, sys
from deepgym.judge import JudgeJob
from deepgym.sandbox import AsyncLocalExecutor, LocalExecutor
from deepgym.session import LocalBackend

kind, command = sys.argv[1:]
env = {'PID_FILE': os.environ['PID_FILE']}
if kind == 'session':
    LocalBackend().exec(command, timeout=600, env=env)
else:
    job = JudgeJob(verifier=command, solution='', timeout=600, env_vars=env)
    if kind == 'sync':
        LocalExecutor().run(job)
    else:
        asyncio.run(AsyncLocalExecutor().run(job))
"""


def _pids(pid_file: Path, within: float) -> list[int]:
    deadline = time.monotonic() + within
    while not pid_file.exists():
        if time.monotonic() > deadline:
            pytest.fail(f'nothing wrote {pid_file} in {within:g}s')
        time.sleep(0.05)
    return [int(pid) for pid in pid_file.read_text().split()]


def _alive(pids: list[int]) -> list[int]:
    alive = []
    for pid in pids:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, 0)
            alive.append(pid)
    return alive


def _assert_gone(pids: list[int], within: float = 10) -> None:
    deadline = time.monotonic() + within
    while _alive(pids) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert _alive(pids) == []


@pytest.mark.parametrize('kind', ['sync', 'async', 'session'])
def test_what_a_killed_host_ran_locally_dies_with_it(tmp_path: Path, kind: str) -> None:
    """A host killed outright runs none of its cleanup: a test runner's timeout, say."""
    pid_file = tmp_path / 'pids'
    command = _SESSION_HANGS if kind == 'session' else _HANGS
    source = str(Path(deepgym.__file__).parents[1])
    env = {
        **os.environ,
        'PID_FILE': str(pid_file),
        'PYTHONPATH': source,
        'TMPDIR': str(tmp_path),
        ALLOW_UNSANDBOXED_ENV: '1',  # only where no sandbox works: the verifier never uses one
    }
    host = subprocess.Popen([sys.executable, '-c', _HOST, kind, command], env=env)
    pids: list[int] = []
    try:
        pids = _pids(pid_file, within=60)
        host.kill()
        host.wait()
        _assert_gone(pids)
    finally:  # never leave a process behind, even when the test fails
        host.kill()
        for pid in _alive(pids):
            os.kill(pid, signal.SIGKILL)


@pytest.mark.parametrize('use_async', [False, True], ids=['sync', 'async'])
async def test_a_judge_that_ends_takes_what_it_left_running_with_it(
    tmp_path: Path, use_async: bool
) -> None:
    pid_file = tmp_path / 'pids'
    verifier = (
        'import os, subprocess\n'
        'quiet = subprocess.DEVNULL\n'
        'child = subprocess.Popen(["sleep", "600"], stdout=quiet, stderr=quiet)\n'
        'open(os.environ["PID_FILE"], "w").write(f"{child.pid}")\n'
        'print(\'{"score": 1.0, "passed": true}\')\n'
    )
    job = JudgeJob(verifier=verifier, solution='', timeout=60, env_vars={'PID_FILE': str(pid_file)})
    if use_async:
        result = await AsyncLocalExecutor().run(job)
    else:
        result = await asyncio.to_thread(LocalExecutor().run, job)
    pids = _pids(pid_file, within=0)
    try:
        assert result.verifier_result.passed
        _assert_gone(pids, within=2)
    finally:
        for pid in _alive(pids):
            os.kill(pid, signal.SIGKILL)


@pytest.mark.parametrize('released', [False, True], ids=['never-released', 'released'])
def test_a_held_command_runs_only_once_its_group_is_watched(tmp_path: Path, released: bool) -> None:
    mark = tmp_path / 'ran'
    with Held(['touch', str(mark)]) as held:
        proc = subprocess.Popen(held.argv, pass_fds=held.pass_fds, start_new_session=True)
        if released:
            held.release(proc.pid)

    assert proc.wait(timeout=30) == (0 if released else 1)
    assert mark.exists() == released


def test_a_watcher_ends_with_the_judge_that_it_watches() -> None:
    """Also with one that was killed, and has told it of nothing."""
    judge = subprocess.Popen(
        [
            sys.executable,
            '-c',
            'import time\nfrom deepgym import solution_runtime\n'
            'solution_runtime._start_watcher()\n'
            'print(solution_runtime._watcher.pid, flush=True)\ntime.sleep(600)\n',
        ],
        env={**os.environ, 'PYTHONPATH': str(Path(deepgym.__file__).parents[1])},
        stdout=subprocess.PIPE,
    )
    with judge:
        watcher = int(judge.stdout.readline())
        assert _alive([watcher])
        judge.kill()
    _assert_gone([watcher])


def test_a_judge_has_one_watcher_for_all_its_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    started = []

    def popen(*args: object, real: type = subprocess.Popen, **options: object) -> object:
        started.append(args)
        time.sleep(0.1)
        return real(*args, **options)

    monkeypatch.setattr(subprocess, 'Popen', popen)
    with ThreadPoolExecutor(4) as pool:
        for _ in range(4):
            pool.submit(solution_runtime._start_watcher)
    assert len(started) == 1


def test_the_watcher_kills_no_group_it_was_not_given() -> None:
    # 0 is the watcher's own group, as is its pid: killing it would leave the rest alive.
    runtime = Path(deepgym.__file__).with_name('solution_runtime.py')
    given = subprocess.Popen(['sleep', '600'], start_new_session=True)
    try:
        watcher = subprocess.Popen(
            [sys.executable, '-I', '-B', str(runtime), '--watch'],
            stdin=subprocess.PIPE,
            env={'DEEPGYM_ISOLATION': '{"kind": "none"}'},
            start_new_session=True,
        )
        watcher.communicate(f'0\n-1\n{watcher.pid}\n{given.pid}\n'.encode(), timeout=30)

        assert watcher.returncode == 0
        assert given.wait(timeout=10) == -signal.SIGKILL
    finally:
        given.kill()


@pytest.mark.parametrize(
    ('watch', 'sweeps'),
    [
        ('from deepgym.process_groups import watch_group as watch', False),
        ('from deepgym.solution_runtime import _start_watcher, _watch_group as watch', True),
    ],
    ids=['of a host', 'of a judge'],
)
def test_only_a_judges_watcher_kills_a_sandbox_users_processes(
    tmp_path: Path, watch: str, sweeps: bool
) -> None:
    # With a sandbox user in DEEPGYM_ISOLATION, the runtime's watcher runs `kill -9 -1` as
    # that user through the spec's prefix. Here the prefix only leaves a mark.
    mark = tmp_path / 'swept'
    prefix = [sys.executable, '-c', 'import sys; open(sys.argv[1], "w")', str(mark)]
    host = (
        f'import subprocess\n{watch}\n'
        'child = subprocess.Popen(["sleep", "600"], start_new_session=True)\n'
        f'{"_start_watcher()" if sweeps else ""}\n'
        'watch(child.pid)\n'
        'print(child.pid)\n'
    )
    env = {
        **os.environ,
        'PYTHONPATH': str(Path(deepgym.__file__).parents[1]),
        'DEEPGYM_ISOLATION': json.dumps({'kind': 'user', 'prefix': prefix}),
    }
    done = subprocess.run([sys.executable, '-c', host], env=env, capture_output=True, text=True)
    pids = [int(done.stdout)]
    try:
        _assert_gone(pids)  # the host exited: the watcher killed the group it was given
        assert mark.exists() == sweeps
    finally:
        for pid in _alive(pids):
            os.kill(pid, signal.SIGKILL)


def test_a_check_before_the_first_start_that_is_cut_off_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the first process of ``bwrap`` was ended, and its child waited for that one for ever."""
    pid_file = tmp_path / 'pids'
    note = f'echo "$$ $!" > {pid_file}.tmp && mv {pid_file}.tmp {pid_file}'
    (launcher := tmp_path / 'python').write_text(f'#!/bin/sh\nsleep 600 &\n{note}\nwait\n')
    launcher.chmod(0o755)
    monkeypatch.setenv('DEEPGYM_PYTHON', str(launcher))
    monkeypatch.setattr(solution_runtime, '_LOAD_TIMEOUT_S', 2)
    with pytest.raises(subprocess.TimeoutExpired):
        solution_runtime._preflight()
    _assert_gone(_pids(pid_file, within=0))


def test_a_session_kills_only_what_it_still_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """The number of a command that has ended can be another program's by then."""
    backend = LocalBackend()
    try:
        backend.exec('true', timeout=30)
        with pytest.raises(SandboxTimeoutError):
            backend.exec('sleep 600', timeout=1)
        at_work = int(backend.exec('sleep 600 > /dev/null 2>&1 & echo $$', timeout=30).output)
        killed = []
        with monkeypatch.context() as patch:
            patch.setattr(session, 'kill_group', killed.append)
            backend.stop_agent_processes()
        assert killed == [at_work]
    finally:
        backend.close()


def test_a_session_ends_all_that_it_runs_when_commands_run_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each start and each end changes what it has noted, also while it goes through that."""
    for name in ('_group_exists', 'kill_group'):
        real = getattr(session, name)

        def slow(group: int, real=real) -> bool | None:
            time.sleep(0.01)  # In here the other commands start and end.
            return real(group)

        monkeypatch.setattr(session, name, slow)
    backend = LocalBackend()
    with ThreadPoolExecutor(8) as threads:
        leaves_one = 'sleep 600 > /dev/null 2>&1 & echo $!'
        ran = threads.map(lambda _: backend.exec(leaves_one, timeout=60), range(24))
        left = [int(result.output) for result in ran]
        assert _alive(left) == left
        running = [threads.submit(backend.exec, 'sleep 30', timeout=60) for _ in range(8)]
        deadline = time.monotonic() + 30
        while len(backend._groups) < len(left) + len(running) and time.monotonic() < deadline:
            time.sleep(0.01)
        backend.close()
        assert {command.result().exit_code for command in running} == {-signal.SIGKILL}
    _assert_gone(left)
