"""In local mode a verdict counts once the verifier has ended, whatever that left running."""

import asyncio
import contextlib
import os
import signal
import subprocess
import sys
import threading
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import pytest

from deepgym import process_output, sandbox, session
from deepgym.exceptions import TimeoutError, VerifierError
from deepgym.judge import JudgeJob
from deepgym.models import VerifierResult
from deepgym.sandbox import AsyncLocalExecutor, LocalExecutor, parse_verifier_output
from deepgym.session import LocalBackend
from tests.test_local_judge_orphans import _alive, _assert_gone

_IGNORES_SIGTERM = 'import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN)\n'
"""What the verifier starts then does so too."""


def _leaves(command: list[str], then: str, **options: object) -> str:
    """A verifier that starts *command*, writes its pid to $PID_FILE and does *then*."""
    return (
        'import json, os, subprocess, time\n'
        f'left = subprocess.Popen({command}, **{options})\n'
        'open(os.environ["PID_FILE"], "w").write(str(left.pid))\n'
        f'{then}\n'
    )


def _verdict(details: int) -> str:
    return f'print(json.dumps({{"score": 1.0, "passed": True, "details": "x" * {details}}}))'


async def _run(kind: str, code: str, pid_file: Path, limit: int = 60) -> VerifierResult:
    """Run *code* as the verifier of a run or of a session, or as a step of a session's agent."""
    env = {'PID_FILE': str(pid_file)}
    job = JudgeJob(verifier=code, solution='', timeout=limit, env_vars=env)
    if kind == 'sync':
        return (await asyncio.to_thread(LocalExecutor().run, job)).verifier_result
    if kind == 'async':
        return (await AsyncLocalExecutor().run(job)).verifier_result
    session = LocalBackend()
    try:
        if kind == 'session':
            printed = (await asyncio.to_thread(session.verify, code, limit, env)).stdout
        else:
            session.write_file('step.py', code.encode())
            step = await asyncio.to_thread(session.exec, f'{session.python} step.py', limit, env)
            printed = step.output
        return parse_verifier_output(printed)
    finally:
        session.close()


@contextlib.contextmanager
def _ending_it(pid_file: Path):
    """End what the verifier left running, also if the test fails."""
    try:
        yield
    finally:
        for pid in _alive([int(pid_file.read_text())]):
            os.kill(pid, signal.SIGKILL)


@pytest.mark.parametrize('kind', ['sync', 'async', 'session'])
@pytest.mark.parametrize('own_session', [False, True], ids=['in-its-group', 'on-its-own'])
@pytest.mark.parametrize(
    ('command', 'details'),
    [
        pytest.param(['sleep', '20'], 3_000_000, id='holds-the-output'),  # a pipe holds 64 KB
        pytest.param(['sh', '-c', 'while echo log; do sleep 0.01; done'], 1, id='writes-on'),
    ],
)
async def test_a_verdict_counts_whatever_the_verifier_left_running(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    kind: str,
    own_session: bool,
    command: list[str],
    details: int,
) -> None:
    monkeypatch.setattr(process_output, '_ENDS_WITHIN_S', 60)
    pid_file = tmp_path / 'pid'
    verifier = _leaves(command, _verdict(details), start_new_session=own_session)
    with _ending_it(pid_file):
        verdict = await _run(kind, verifier, pid_file)
        assert (verdict.score, len(verdict.details)) == (1.0, details)
        if not own_session:
            _assert_gone([int(pid_file.read_text())])
        elif command[0] == 'sleep':
            assert _alive([int(pid_file.read_text())])  # so nobody waited for its end


@pytest.mark.parametrize('kind', ['sync', 'async', 'session'])
async def test_what_it_left_running_may_print_the_verdict(tmp_path: Path, kind: str) -> None:
    late = [sys.executable, '-c', f'import json, time; time.sleep(1); {_verdict(1)}']
    verifier = _leaves(late, 'pass', stderr=subprocess.DEVNULL)
    assert (await _run(kind, verifier, tmp_path / 'pid')).score == 1.0


@pytest.mark.parametrize('kind', ['sync', 'async', 'session'])
async def test_nobody_waits_for_a_verdict_after_the_verifiers_own_json(
    tmp_path: Path, kind: str
) -> None:
    late = [sys.executable, '-c', f'import json, time; time.sleep(1); {_verdict(1)}']
    verifier = _leaves(late, 'print(json.dumps({"status": "failed"}))', stderr=subprocess.DEVNULL)
    with pytest.raises(VerifierError, match='only status'):
        await _run(kind, verifier, tmp_path / 'pid')


@pytest.mark.parametrize('kind', ['sync', 'async', 'session'])
async def test_without_a_verdict_only_what_is_in_its_group_is_waited_for(
    tmp_path: Path, kind: str
) -> None:
    pid_file = tmp_path / 'pid'
    with _ending_it(pid_file):
        with pytest.raises(VerifierError):
            await _run(kind, _leaves(['sleep', '20'], 'pass', start_new_session=True), pid_file)
        assert _alive([int(pid_file.read_text())])


@pytest.mark.parametrize('kind', ['sync', 'async', 'session'])
async def test_a_process_that_nobody_collected_is_not_waited_for(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: str
) -> None:
    """In some containers one that has ended stays in its group, and holds nothing any more."""
    monkeypatch.setattr(process_output, 'still_ours', lambda leader: True)
    with pytest.raises(VerifierError):
        await _run(kind, 'pass', tmp_path / 'pid', limit=1)


@pytest.mark.parametrize('kind', ['sync', 'async', 'session'])
@pytest.mark.parametrize('in_time', [True, False], ids=['in-time', 'at-its-limit'])
async def test_a_program_that_was_given_the_number_of_a_verifier_is_spared(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: str, in_time: bool
) -> None:
    """The system may do that once the verifier and all in its group have ended."""
    another = subprocess.Popen(['sleep', '600'], start_new_session=True)
    waits, waits_async = process_output.output_of, process_output.async_output_of

    def ended(leader: subprocess.Popen | asyncio.subprocess.Process) -> None:
        first, leader.pid = leader.pid != another.pid, another.pid
        if first and not in_time:
            raise asyncio.TimeoutError if kind == 'async' else subprocess.TimeoutExpired('it', 60)

    def output_of(leader: subprocess.Popen, *args: object, **options: object) -> object:
        printed = waits(leader, *args, **options)
        ended(leader)
        return printed

    async def async_output_of(leader: asyncio.subprocess.Process, *args: object) -> object:
        printed = await waits_async(leader, *args)
        ended(leader)
        return printed

    monkeypatch.setattr(sandbox, 'async_output_of', async_output_of)
    monkeypatch.setattr(session if kind == 'session' else sandbox, 'output_of', output_of)
    try:
        with contextlib.nullcontext() if in_time else pytest.raises(TimeoutError):
            await _run(kind, f'import json; {_verdict(1)}', tmp_path / 'pid')
        assert another.poll() is None
    finally:
        another.kill()
        another.wait()


@pytest.mark.parametrize('kind', ['sync', 'async'])
async def test_the_shared_memory_of_a_verifier_is_deleted(tmp_path: Path, kind: str) -> None:
    """Python has a process for that, which waits until the others have ended."""
    verifier = (
        'import json, os, subprocess\n'
        'from multiprocessing import resource_tracker, shared_memory\n'
        'stdout = os.dup(1)\n'
        'os.dup2(os.open(os.devnull, os.O_WRONLY), 1)  # what starts now holds only stderr\n'
        'kept = shared_memory.SharedMemory(create=True, size=9)\n'
        'subprocess.Popen(["sleep", "20"], pass_fds=[resource_tracker.getfd()])  # like a worker\n'
        'verdict = {"score": 1.0, "passed": True, "details": kept.name}\n'
        'os.write(stdout, json.dumps(verdict).encode())\n'
        'os._exit(0)  # as after a verify function\n'
    )
    kept = (await _run(kind, verifier, tmp_path / 'pid')).details
    with pytest.raises(FileNotFoundError):
        SharedMemory(kept)


@pytest.mark.parametrize('kind', ['sync', 'async'])
async def test_what_does_not_end_when_it_is_asked_to_is_killed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: str
) -> None:
    monkeypatch.setattr(process_output, '_ENDS_WITHIN_S', 0.1)
    pid_file, ended = tmp_path / 'pid', tmp_path / 'ended-by-itself'
    command = ['sh', '-c', f'sleep 20; touch {ended}']
    with _ending_it(pid_file):
        verdict = await _run(kind, _IGNORES_SIGTERM + _leaves(command, _verdict(1)), pid_file)
        assert verdict.score == 1.0
        _assert_gone([int(pid_file.read_text())])
        assert not ended.exists()


async def test_a_cancelled_run_ends_what_it_was_waiting_for(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pid_file = tmp_path / 'pid'
    verifier = _leaves(['sleep', '20'], _verdict(1))
    run = asyncio.ensure_future(_run('async', verifier, pid_file))
    monkeypatch.setattr(process_output, 'ask_to_end', lambda group: run.cancel())
    with _ending_it(pid_file):
        with pytest.raises(asyncio.CancelledError):
            await run
        _assert_gone([int(pid_file.read_text())])


@pytest.mark.parametrize('kind', ['sync', 'async', 'session', 'step'])
async def test_a_hang_ends_at_its_limit_whatever_was_left_running(
    tmp_path: Path, kind: str
) -> None:
    pid_file = tmp_path / 'pid'
    hangs = _leaves(['sleep', '30'], 'time.sleep(60)', start_new_session=True)
    with _ending_it(pid_file):
        with pytest.raises(TimeoutError):
            await _run(kind, hangs, pid_file, limit=1)
        assert _alive([int(pid_file.read_text())])  # so nobody waited for its end


@pytest.mark.parametrize('kind', ['sync', 'async'])
async def test_what_is_printed_after_the_verifiers_end_is_not_its_verdict(
    tmp_path: Path, kind: str
) -> None:
    """A server that is asked to end may log that, and in JSON."""
    ready = tmp_path / 'ready'
    server = f"trap 'echo {{}}; exit' TERM; touch {ready}; while :; do sleep 0.05; done"
    starts = f'while not os.path.exists("{ready}"): time.sleep(0.01)\n{_verdict(1)}'
    verifier = _leaves(['sh', '-c', server], starts)
    assert (await _run(kind, verifier, tmp_path / 'pid')).score == 1.0


@pytest.mark.parametrize('elsewhere', [False, True], ids=['holds-the-output', 'writes-elsewhere'])
def test_what_a_sessions_verifier_left_running_lives_until_that_closes(
    tmp_path: Path, elsewhere: bool
) -> None:
    """It may be a server for the next step's verifier."""
    pid_file = tmp_path / 'pid'
    options = {'stdout': subprocess.DEVNULL, 'stderr': subprocess.DEVNULL} if elsewhere else {}
    session = LocalBackend()
    with _ending_it(pid_file):
        try:
            verifier = _leaves(['sleep', '20'], _verdict(1), **options)
            session.verify(verifier, 60, {'PID_FILE': str(pid_file)})
            assert _alive([int(pid_file.read_text())])
        finally:
            session.close()
        _assert_gone([int(pid_file.read_text())])


def test_a_session_reads_on_what_its_verifier_left_running_prints(tmp_path: Path) -> None:
    """More than a pipe holds, as the log of a server may be. No verdict has any of it."""
    asked, answers = tmp_path / 'asked', tmp_path / 'answers'
    logs = 'head -c 999999 /dev/zero'
    server = (
        f'until [ -e {asked} ]; do sleep 0.05; done; {logs} && {logs} >&2 && touch {answers} && '
        'while :; do echo {}; echo {} >&2; done'
    )
    asks = (
        f'import json, os, time\nopen("{asked}", "w").close()\n'
        f'while not os.path.exists("{answers}"): time.sleep(0.05)\n{_verdict(1)}'
    )
    session, before = LocalBackend(), set(threading.enumerate())
    try:
        for verifier in (_leaves(['sh', '-c', server], _verdict(1)), asks):
            printed = session.verify(verifier, 10, {'PID_FILE': str(tmp_path / 'pid')})
            assert printed.stdout == '{"score": 1.0, "passed": true, "details": "x"}\n'
            assert printed.stderr == ''
        readers = set(threading.enumerate()) - before
        assert readers and all(reader.daemon for reader in readers)  # so the host can exit
    finally:
        session.close()
    for reader in readers:
        reader.join(10)
        assert not reader.is_alive()


def test_a_step_of_an_agent_shows_what_it_prints_in_the_background() -> None:
    session = LocalBackend()
    try:
        step = session.exec("(sleep 0.5; echo later) & echo '{}'", 60)  # as a verdict looks
        assert step.output == '{}\nlater\n'
    finally:
        session.close()


@pytest.mark.parametrize('kind', ['sync', 'async', 'session'])
async def test_a_verifier_may_print_what_is_not_utf8(tmp_path: Path, kind: str) -> None:
    prints = 'import json, os\nos.write(1, b"caf\\xe9\\n")\nos.write(2, b"caf\\xe9")\n'
    assert (await _run(kind, prints + _verdict(1), tmp_path / 'pid')).score == 1.0
