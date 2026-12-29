"""What a session in local mode ends when it closes: all that it still runs, and nothing else.

A command that has ended had a process number, and the system gives that to another program."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest

from deepgym import process_groups, session
from deepgym.process_groups import Held, still_ours
from deepgym.sandboxes import SandboxTimeoutError
from deepgym.session import LocalBackend
from tests.test_local_judge_orphans import _alive, _assert_gone


def test_a_session_kills_only_what_it_still_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """After each command it forgets all that have ended, also one whose program ended later."""
    backend = LocalBackend()
    try:
        until_told = 'while [ ! -e end ]; do sleep 0.01; done > /dev/null 2>&1 & echo $!'
        left = int(backend.exec(until_told, timeout=30).output)
        at_work = int(backend.exec('sleep 600 > /dev/null 2>&1 & echo $$', timeout=30).output)
        backend.write_file('end', b'')
        _assert_gone([left])
        with pytest.raises(SandboxTimeoutError):
            backend.exec('exec sleep 600', timeout=1)
        assert [command.pid for command in backend._commands] == [at_work]
        killed = []
        with monkeypatch.context() as patch:
            patch.setattr(session, 'kill_group', killed.append)
            backend.stop_agent_processes()
        assert killed == [at_work]
    finally:
        backend.close()


def test_a_session_forgets_what_it_has_stopped_before_it_runs_more(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The final verifier, say, which can run for long."""
    backend = LocalBackend()
    try:
        stopped = int(backend.exec('sleep 600 > /dev/null 2>&1 & echo $!', timeout=30).output)
        backend.stop_agent_processes()
        _assert_gone([stopped])
        noted = []

        def starts(argv: list[str]) -> Held:
            noted.append(set(backend._commands))
            return Held(argv)

        monkeypatch.setattr(session, 'Held', starts)
        backend.exec('true', timeout=30)
        assert noted == [set()]
    finally:
        backend.close()


def test_a_session_spares_a_program_that_was_given_the_number_of_its_command() -> None:
    """What the command had left running ended by itself, and no other command came after that."""
    backend = LocalBackend()
    another = subprocess.Popen(['sleep', '600'], start_new_session=True)
    try:
        command = subprocess.Popen(['true'])
        command.wait()
        command.pid = another.pid
        backend._commands.add(command)
        backend.close()
        with pytest.raises(subprocess.TimeoutExpired):
            another.wait(timeout=1)
    finally:
        another.kill()
        another.wait()


def test_a_command_has_ended_once_a_program_of_another_user_has_its_number(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The system refuses to signal that program, so it does run."""
    command = subprocess.Popen(['true'])
    command.wait()
    monkeypatch.setattr(os, 'kill', Mock(side_effect=PermissionError))
    monkeypatch.setattr(process_groups, '_group_exists', lambda _: True)
    assert not still_ours(command)


def test_a_session_ends_all_that_it_runs_when_commands_run_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each start and each end changes what it has noted, also while it goes through that."""
    for name in ('still_ours', 'kill_group'):
        real = getattr(session, name)

        def slow(of: subprocess.Popen | int, real=real) -> bool | None:
            time.sleep(0.01)  # In here the other commands start and end.
            return real(of)

        monkeypatch.setattr(session, name, slow)
    backend = LocalBackend()
    with ThreadPoolExecutor(8) as threads:
        leaves_one = 'sleep 600 > /dev/null 2>&1 & echo $!'
        ran = threads.map(lambda _: backend.exec(leaves_one, timeout=60), range(24))
        left = [int(result.output) for result in ran]
        assert _alive(left) == left
        running = [threads.submit(backend.exec, 'sleep 30', timeout=60) for _ in range(8)]
        deadline = time.monotonic() + 30
        while len(backend._commands) < len(left) + len(running) and time.monotonic() < deadline:
            time.sleep(0.01)
        backend.close()
        assert {command.result().exit_code for command in running} == {-signal.SIGKILL}
    _assert_gone(left)
