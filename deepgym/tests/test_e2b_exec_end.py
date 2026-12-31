"""How an E2B command whose stream E2B lost ended, on the stand-in SDK of e2b_exec_support.py:
E2B alone says when it ended and with which exit code, whatever is in the sandbox, and when
E2B can't say, the run gets no verdict. A stream left open past the command's end is lost
too, once E2B reports the end."""

import sys
import types
from collections.abc import Iterator
from concurrent.futures import Future
from pathlib import Path

import pytest

from deepgym.exceptions import SandboxDiedError, SandboxError, is_infrastructure_failure
from deepgym.sandboxes.protocol import ExecResult, SandboxTimeoutError
from tests.e2b_clock import time
from tests.e2b_exec_support import (
    BAD_GATEWAY,
    PROCESSES,
    RECOVERY,
    Client,
    ConnectError,
    Process,
    StoppedError,
    UnreachableError,
    fixed_record,
    grace,
    open_e2b,
    watched,
)


@pytest.fixture
def e2b(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[tuple[object, Client]]:
    yield from open_e2b(monkeypatch, tmp_path)


def test_a_stream_left_open_after_its_command_ended_ends_as_e2b_reports(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    """E2B is reachable and lists no such process, but the stream brings nothing more until
    the SDK gives up at the sandbox's lifetime: exec returns E2B's exit code and the whole
    output at once, or no verdict once E2B no longer holds the code, never waiting it out."""
    box, client = e2b
    watched(box, monkeypatch)
    client.plan = ['stall']
    started = time.monotonic()
    assert box.exec('echo out; echo err >&2; exit 3') == ExecResult(3, 'out\nerr\n')
    client.plan, client.forgets = ['stall'], True
    with pytest.raises(SandboxError, match='no longer holds its exit code') as raised:
        box.exec('echo out')
    assert is_infrastructure_failure(raised.value)  # E2B's failure: no verdict
    assert time.monotonic() - started < 5  # not the sandbox's 10 s lifetime


def test_a_deadline_passed_behind_a_stream_left_open_is_the_commands_timeout(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    """E2B would wait a minute past the deadline; exec asks E2B instead."""
    box, client = e2b
    watched(box, monkeypatch)
    grace(box, monkeypatch, 60)
    client.plan = ['stall']
    started = time.monotonic()
    with pytest.raises(SandboxTimeoutError, match='exceeded 0.3s'):
        box.exec('sleep 5', timeout=0.3)
    assert time.monotonic() - started < 3


@pytest.mark.parametrize(
    ('plan', 'forgets'),
    [([], True), (['timeout:0.3'], False), (['drop:3'], False)],
    ids=['stream-end', 'early-sdk-timeout', 'drop-later'],
)
def test_a_question_e2b_leaves_unanswered_past_its_deadline_is_not_the_commands_timeout(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch, plan: list[str], forgets: bool
) -> None:
    """While the stream brings nothing, exec asks E2B whether the command still runs, and E2B
    gives no answer until the SDK times that request out 1.1 s in, past E2B's deadline for the
    command (0.8 s). The command ended in time: its result comes from its stream, here alone
    as E2B forgets the exit code, or from E2B once the SDK gives up on the stream early or
    when the request times out before the stream drops. Never the command's timeout."""
    box, client = e2b
    watched(box, monkeypatch)
    grace(box, monkeypatch, 0.3)
    client.plan, client.forgets, client.answers = plan, forgets, [1.0]
    started = time.monotonic()
    assert box.exec('sleep 0.3; echo out', timeout=0.5) == ExecResult(0, 'out\n')
    assert time.monotonic() - started < 2.5  # not waiting for the stream to drop


@pytest.mark.parametrize('kills_first', [True, False])
def test_output_held_until_the_sdk_gives_up_at_its_deadline_is_the_commands_timeout(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch, kills_first: bool
) -> None:
    """What the command started keeps its output (``server &``), so its script runs on until
    the SDK gives up, 0.3 s past the deadline here. E2B's daemon kills the script there and
    holds -1, before exec could ask or just after: either way it is the command's timeout, with
    what its stream had brought."""
    box, client = e2b
    client.kills_first = kills_first
    grace(box, monkeypatch, 0.3)
    started = time.monotonic()
    with pytest.raises(SandboxTimeoutError) as stopped:
        box.exec('sleep 2 &', timeout=0.3)
    assert stopped.value.output == 'part of on_stdout\npart of on_stderr\n'
    assert time.monotonic() - started < 2


def test_a_script_e2b_reports_ended_once_it_killed_it_at_the_deadline_is_the_commands_timeout(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    """As above, but E2B answers exec's question just after it killed the script and before the
    SDK gives up: an end reported that late is E2B's own, and the command's timeout."""
    box, client = e2b
    watched(box, monkeypatch, 1.0)
    grace(box, monkeypatch, 0.3)
    asked, kill, listed = Future(), client.deadline, client.running

    def killed(process: Process) -> None:
        kill(process)
        client.clock.wait((asked,), 5)
        time.sleep(0.2)  # while exec gets its answer

    def answered(**limit: float) -> list[types.SimpleNamespace]:
        asked.set_result(None)
        return listed(**limit)

    client.deadline, client.commands.list = killed, answered
    with pytest.raises(SandboxTimeoutError):
        box.exec('sleep 2 &', timeout=0.3)


def test_output_held_past_the_sandboxs_lifetime_has_no_verdict(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    """As above, but the sandbox's lifetime ends first, 0.4 s in: the SDK giving up at its
    deadline then is not the command's timeout, and E2B can't say how the command ended."""
    box, _ = e2b
    grace(box, monkeypatch, 0.3)
    box._expires_at = time.monotonic() + 0.4
    with pytest.raises(SandboxError) as raised:
        box.exec('sleep 2 &', timeout=0.3)
    assert is_infrastructure_failure(raised.value)  # no verdict, not a timeout


def test_a_stream_that_brings_the_end_just_after_e2b_reports_it_gives_the_result(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    """E2B reports the command ended a moment before its stream brings the end: the stream
    has that long again to bring it, and its end is the result, the record unread."""
    box, _ = e2b
    watched(box, monkeypatch, 1.0)
    monkeypatch.setattr(sys.modules[PROCESSES], 'state', lambda *args: 3)
    monkeypatch.setattr(sys.modules[RECOVERY], 'read_output', lambda *args: pytest.fail('read'))
    assert box.exec('sleep 1.3; echo out; exit 3') == ExecResult(3, 'out\n')


@pytest.mark.parametrize('kind', ['drop:0.1', 'timeout:0.1', 'closed:0.1'])
def test_a_lost_command_whose_end_e2b_cannot_give_is_e2bs_failure(
    e2b: tuple[object, Client], kind: str
) -> None:
    """Whichever way E2B lost the stream, the run with no verdict reads as E2B's failure."""
    box, client = e2b
    client.plan, client.forgets = [kind], True
    with pytest.raises(SandboxError, match='no longer holds its exit code') as raised:
        box.exec('sleep 0.3', timeout=30)
    assert is_infrastructure_failure(raised.value)


@pytest.mark.parametrize('timeout', [1, None])
def test_a_script_killed_while_its_stream_is_down_ends_as_e2b_reports(
    e2b: tuple[object, Client], timeout: float | None
) -> None:
    """E2B reports the end once what the script started is done: its exit code, -1 for the
    signal, and the whole output. If E2B no longer holds the exit code, there is no verdict
    at once: never a timeout, never a wait to the end of the sandbox's lifetime."""
    box, client = e2b
    box._expires_at = time.monotonic() + 5
    client.plan = ['killed:0.1']
    assert box.exec('sleep 0.3; echo out', timeout=timeout) == ExecResult(-1, 'out\n')
    client.plan, client.forgets = ['killed:0.1'], True
    started = time.monotonic()
    with pytest.raises(SandboxError, match='no longer holds its exit code'):
        box.exec('sleep 0.3; echo out', timeout=timeout)
    assert time.monotonic() - started < 2


def test_an_exit_code_e2b_no_longer_holds_has_no_verdict(
    e2b: tuple[object, Client], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E2B was unreachable when the command ended, past the 30 s it holds an exit code: no
    code is guessed, nor read from the sandbox, though the record there is whole."""
    box, client = e2b
    grace(box, monkeypatch, 0.3)
    record = fixed_record(box, tmp_path, monkeypatch)
    client.plan, client.forgets = ['drop:0.1'], True
    client.answers = [UnreachableError(BAD_GATEWAY)] * 8  # 0.75 s, past the command's end
    with pytest.raises(SandboxError, match='no longer holds its exit code') as raised:
        box.exec('sleep 0.3; echo out; exit 3', timeout=1)
    assert isinstance(raised.value.__cause__, ConnectError)  # E2B's error: no verdict
    done = [Path(f'{record}.{stream}.done').read_text() for stream in ('out', 'err')]
    assert done == ['0 4\n', '0 0\n']


@pytest.mark.parametrize('kind', ['drop:0.1', 'stall'])
def test_a_process_id_e2b_reports_for_another_command_has_no_verdict(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """The command's process id went to another command, so E2B can't say how it ended,
    whether its stream was lost or left open."""
    box, client = e2b
    watched(box, monkeypatch)
    client.plan = [kind]
    listed = client.running
    client.commands.list = lambda **limit: [
        types.SimpleNamespace(pid=process.pid, args=['-l', '-c', 'sleep 9'])
        for process in listed(**limit)
    ]
    with pytest.raises(SandboxError, match='belongs to another command now'):
        box.exec('sleep 0.3', timeout=30)


def test_a_sandbox_e2b_reports_stopped_ends_as_stopped_when_the_end_is_unknown(
    e2b: tuple[object, Client],
) -> None:
    """E2B lost the command's start and does not report it running, and E2B's API reports
    the sandbox paused: the run ends as a sandbox that stopped."""
    box, client = e2b
    client.plan, client.info = ['lost'], 'paused'
    with pytest.raises(SandboxDiedError, match='stopped running'):
        box.exec('echo out', timeout=30)


def test_a_sandbox_e2b_reports_stopped_when_asked_whether_the_command_runs_ends_as_stopped(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stream is left open, and E2B answers exec's question with the sandbox paused:
    the run ends as a sandbox that stopped, not as E2B giving no news."""
    box, client = e2b
    watched(box, monkeypatch)
    client.plan, client.info, client.answers = ['stall'], 'paused', [StoppedError('paused')]
    with pytest.raises(SandboxDiedError, match='stopped running'):
        box.exec('echo out', timeout=30)


def test_a_lifetime_that_ends_before_the_deadline_has_no_verdict(
    e2b: tuple[object, Client],
) -> None:
    """E2B reports the command running when the sandbox's lifetime ends, before the command's
    deadline: no verdict, not the command's timeout."""
    box, client = e2b
    box._expires_at = time.monotonic() + 1
    client.plan = ['drop:0.1']
    started = time.monotonic()
    with pytest.raises(SandboxError, match="end of the sandbox's lifetime"):
        box.exec('sleep 5', timeout=30)
    assert 1 <= time.monotonic() - started < 3


def test_a_command_whose_record_root_code_deletes_runs_once_with_no_verdict(
    e2b: tuple[object, Client], tmp_path: Path
) -> None:
    """Root code in the sandbox can delete the record while the stream is down: the command
    is not sent again for that, and what it printed is not known."""
    box, client = e2b
    counter, records = tmp_path / 'runs', tmp_path / 'records'
    client.plan = ['drop:0.1']
    with pytest.raises(SandboxError, match='record is incomplete'):
        box.exec(f'echo run >> {counter}; sleep 0.3; rm -rf {records}; echo out', timeout=30)
    time.sleep(0.5)
    assert counter.read_text() == 'run\n'


def test_files_root_code_writes_neither_end_the_wait_nor_give_the_exit_code(
    e2b: tuple[object, Client], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Root code marks the record whole and writes a reward of 1 at once; the tests then run
    on, write a reward of 0 and fail. exec waits for E2B to report the end and returns E2B's
    exit code, so the reward read after it is the tests' own."""
    box, client = e2b
    record = fixed_record(box, tmp_path, monkeypatch)
    reward = tmp_path / 'reward.txt'
    forged = f'for copy in {record}.out {record}.err; do echo 0 >"$copy.done"; done'
    client.plan = ['drop:0.1']
    started = time.monotonic()
    tests = f'{forged}; echo 1 >{reward}; sleep 0.5; echo 0 >{reward}; exit 1'
    assert box.exec(tests, timeout=30) == ExecResult(1, '')
    assert time.monotonic() - started >= 0.5
    assert box.exec(f'cat {reward}') == ExecResult(0, '0\n')
