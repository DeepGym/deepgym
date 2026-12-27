"""E2B commands whose stream E2B loses, on the stand-in SDK of e2b_exec_support.py: the stream
drops while the command runs on, E2B's front end answers 502, or the SDK gives up early.
Whether the command ran and how it ended come from E2B, and what it printed from its record,
whole, or the run gets no verdict (see test_e2b_exec_end.py for E2B's say on the end)."""

import sys
import types
from collections.abc import Iterator
from pathlib import Path

import pytest

from deepgym.exceptions import SandboxDiedError, SandboxError
from deepgym.sandboxes.protocol import ExecResult, SandboxTimeoutError
from tests.e2b_clock import time
from tests.e2b_exec_support import (
    BAD_GATEWAY,
    CONTACT,
    OUTPUT,
    STREAM,
    Client,
    SlowError,
    UnreachableError,
    fixed_record,
    grace,
    open_e2b,
)


@pytest.fixture
def e2b(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[tuple[object, Client]]:
    yield from open_e2b(monkeypatch, tmp_path)


def _counted(tmp_path: Path) -> tuple[str, Path]:
    """Return a command that counts its runs in a file, and that file."""
    counter = tmp_path / 'runs'
    return f'echo run >> {counter}; sleep 0.3; echo out; echo err >&2; exit 3', counter


@pytest.mark.parametrize('timeout', [30, None])
def test_a_dropped_stream_gives_the_whole_output_and_exit_code(
    e2b: tuple[object, Client], tmp_path: Path, timeout: float | None
) -> None:
    """Even with no deadline, when exec waits as long as the sandbox runs."""
    box, client = e2b
    command, counter = _counted(tmp_path)
    client.plan = ['drop:0.1']
    assert box.exec(command, timeout=timeout) == ExecResult(3, 'out\nerr\n')
    assert counter.read_text() == 'run\n'


@pytest.mark.parametrize('kind', ['timeout:0.1', 'closed:0.1'])
def test_e2b_ending_the_stream_early_is_not_the_commands_end(
    e2b: tuple[object, Client], kind: str
) -> None:
    """The SDK giving up before the deadline, or the stream closing with no end in it."""
    box, client = e2b
    client.plan = [kind]
    assert box.exec('sleep 0.3; echo done', timeout=30) == ExecResult(0, 'done\n')


def test_e2b_giving_up_past_the_deadline_but_before_its_own_is_not_the_commands_timeout(
    e2b: tuple[object, Client],
) -> None:
    """The SDK gives up 0.5 s in: past the command's 0.2 s deadline, but before its own, 15 s
    later. The command ended in time, and E2B still says how."""
    box, client = e2b
    client.plan = ['timeout:0.5']
    assert box.exec('echo done', timeout=0.2) == ExecResult(0, 'done\n')


@pytest.mark.parametrize('kind', ['drop:0.7', 'unreachable:0.7', 'timeout:0.7'])
def test_a_stream_lost_past_e2bs_deadline_is_asked_about(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """E2B's deadline for the stream is 0.6 s in. A stream dropped past it, one E2B's front end
    answers 502 on, or one the SDK gives up on there is asked about like any other lost
    stream, and the command had ended."""
    box, client = e2b
    grace(box, monkeypatch, 0.3)
    client.plan = [kind]
    assert box.exec('echo out; exit 3', timeout=0.3) == ExecResult(3, 'out\n')


def test_an_answer_that_it_runs_is_no_timeout_where_e2b_gave_it_before_the_deadline(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Over a slow line E2B's answer can arrive long after E2B gave it: that the command runs,
    past E2B's deadline for its stream (1.5 s) here, when it had ended in time."""
    box, client = e2b
    grace(box, monkeypatch, 0.5)
    client.plan, listed = ['drop:0.1'], client.running

    def late(**limit: float) -> list[types.SimpleNamespace]:
        client.commands.list = listed  # the next answers come at once
        answer = listed(**limit)
        time.sleep(1.5)  # while it is on its way
        return answer

    client.commands.list = late
    assert box.exec('sleep 0.3; echo out; exit 3', timeout=1) == ExecResult(3, 'out\n')


@pytest.mark.parametrize(
    'kind', ['refuse', 'full', 'handles', 'handles:stdout pipe', 'handles:stderr pipe']
)
def test_a_command_that_was_never_started_is_sent_again_and_runs_once(
    e2b: tuple[object, Client], tmp_path: Path, kind: str
) -> None:
    """Its connection was never made, or E2B's daemon says that it could not start it."""
    box, client = e2b
    command, counter = _counted(tmp_path)
    client.plan = [kind, kind]
    assert box.exec(command, timeout=30) == ExecResult(3, 'out\nerr\n')
    assert counter.read_text() == 'run\n'


@pytest.mark.parametrize('kind', ['late', 'reset'])
def test_a_command_e2b_may_have_got_is_found_not_sent_again(
    e2b: tuple[object, Client], tmp_path: Path, kind: str
) -> None:
    """E2B answered 502, or the connection was reset, but it started the command, which is
    found by its record among the processes E2B runs."""
    box, client = e2b
    command, counter = _counted(tmp_path)
    client.commands.run('sleep 5', background=True, timeout=30)
    client.plan = [kind]
    assert box.exec(command, timeout=30) == ExecResult(3, 'out\nerr\n')
    time.sleep(0.5)
    assert counter.read_text() == 'run\n'


def test_a_command_e2b_may_have_got_and_does_not_report_has_no_verdict(
    e2b: tuple[object, Client], tmp_path: Path
) -> None:
    """E2B answered 502 and reports no such command running: it may have run already."""
    box, client = e2b
    command, counter = _counted(tmp_path)
    client.plan = ['lost']
    with pytest.raises(SandboxError, match='may have run already') as raised:
        box.exec(command, timeout=30)
    assert isinstance(raised.value.__cause__, UnreachableError)  # E2B's error: no verdict
    time.sleep(0.5)
    assert not counter.exists()  # and not sent again


def test_e2b_giving_no_start_by_the_sdks_deadline_is_not_the_commands_timeout(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    """E2B never reported the command started, so its deadline passing says nothing of it, and
    E2B reports no such command running: it may have run already."""
    box, client = e2b
    grace(box, monkeypatch, 0.1)
    client.plan = ['hung']
    with pytest.raises(SandboxError, match='may have run already'):
        box.exec('echo out', timeout=0.1)


def test_a_command_that_ran_past_its_deadline_is_its_timeout(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whether E2B reports it killed at its deadline, or running once E2B would stop waiting
    for it: this one ignores the deadline's SIGTERM, until the SIGKILL 2 s later."""
    box, client = e2b
    grace(box, monkeypatch, 0.5)
    with pytest.raises(SandboxTimeoutError, match='exceeded 0.3s'):
        box.exec('sleep 5', timeout=0.3)
    client.plan = ['drop:0.1']
    started = time.monotonic()
    with pytest.raises(SandboxTimeoutError, match='exceeded 0.3s'):
        box.exec('trap "" TERM; sleep 5', timeout=0.3)
    assert time.monotonic() - started < 2  # once E2B would stop waiting: 0.8 s


def test_an_exit_of_124_before_the_deadline_is_the_commands_own(
    e2b: tuple[object, Client],
) -> None:
    box, client = e2b
    client.plan = ['drop:0.1']
    assert box.exec('sleep 0.2; exit 124', timeout=30) == ExecResult(124, '')


def test_a_sandbox_e2b_gives_no_news_of_is_unreachable_after_the_window(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    """E2B's API gives no answer either; the message names the window."""
    box, client = e2b
    monkeypatch.setattr(sys.modules[CONTACT], 'UNREACHABLE_S', 0.5)
    client.plan, client.answers = ['timeout:0.1'], [UnreachableError(BAD_GATEWAY)] * 100
    client.info = ConnectionError('E2B API unreachable')
    started = time.monotonic()
    with pytest.raises(SandboxError, match='not reachable') as raised:
        box.exec('sleep 5', timeout=30)
    assert time.monotonic() - started >= 0.5
    assert "before the command's 30s deadline" in str(raised.value)
    assert 'no news of the command for 0.5s' in str(raised.value)
    assert isinstance(raised.value.__cause__, SlowError)  # E2B's error: no verdict


def test_a_sandbox_e2b_gives_no_news_of_while_its_stream_is_silent_is_unreachable_too(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing ends the stream here, so exec's own questions must, long before the SDK gives up
    on it at its deadline (4.5 s)."""
    box, client = e2b
    monkeypatch.setattr(sys.modules[STREAM], 'WATCH_S', 0.1)
    monkeypatch.setattr(sys.modules[CONTACT], 'UNREACHABLE_S', 0.5)
    grace(box, monkeypatch, 0.5)
    client.plan, client.answers = ['stall'], [UnreachableError(BAD_GATEWAY)] * 1000
    started = time.monotonic()
    with pytest.raises(SandboxError, match='not reachable'):
        box.exec('sleep 5', timeout=4)
    assert time.monotonic() - started < 3


def test_e2b_taking_no_connection_for_the_window_is_unreachable(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The window counts from the first refusal, not each one."""
    box, client = e2b
    monkeypatch.setattr(sys.modules[CONTACT], 'UNREACHABLE_S', 0.5)
    client.plan = ['refuse'] * 100
    with pytest.raises(SandboxError, match='was never started, and E2B gave no news of the'):
        box.exec('echo out', timeout=30)


@pytest.mark.parametrize('state', ['paused', 'gone'])
def test_e2b_reporting_the_sandbox_stopped_ends_the_wait(
    e2b: tuple[object, Client], state: str
) -> None:
    box, client = e2b
    client.plan, client.answers = ['drop:0.1'], [UnreachableError(BAD_GATEWAY)] * 100
    gone = sys.modules['e2b'].SandboxNotFoundException('sandbox not found')
    client.info = gone if state == 'gone' else state
    with pytest.raises(SandboxDiedError, match='stopped running'):
        box.exec('sleep 5', timeout=30)


def test_502s_shorter_than_the_window_are_waited_out_while_e2b_reports_it_running(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each stretch with no news is shorter than the window, the whole wait longer: the
    window counts from E2B's last news, and E2B's API says the sandbox runs throughout."""
    box, client = e2b
    monkeypatch.setattr(sys.modules[CONTACT], 'UNREACHABLE_S', 1.0)
    client.plan = ['drop:0.1']
    client.answers = [None] * 30 + [UnreachableError(BAD_GATEWAY)] * 4  # 1.5 s of news first
    assert box.exec('sleep 2.5; echo out; exit 3', timeout=30) == ExecResult(3, 'out\n')


def test_a_command_sent_again_gets_its_whole_deadline(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    """E2B takes no connection for longer than the deadline and grace; the command sent then
    runs 0.5 s of its 1 s deadline, its stream lost."""
    box, client = e2b
    grace(box, monkeypatch, 0.3)
    client.plan = ['refuse'] * 14 + ['drop:0.1']  # about 1.4 s of refusals
    assert box.exec('sleep 0.5; echo out', timeout=1) == ExecResult(0, 'out\n')


@pytest.mark.parametrize('stream', ['out', 'err'])
def test_an_incomplete_record_has_no_verdict(
    e2b: tuple[object, Client], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stream: str
) -> None:
    """A copy of what the command printed could not be written whole: none is given."""
    box, client = e2b
    record = fixed_record(box, tmp_path, monkeypatch)
    Path(f'{record}.{stream}').mkdir(parents=True)  # where tee can't write its copy
    client.plan = ['drop:0.1']
    with pytest.raises(SandboxError, match='record is incomplete') as raised:
        box.exec('sleep 0.3; echo out; echo err >&2', timeout=30)
    assert raised.value.__cause__.__cause__.__class__ is ConnectionResetError


def test_a_command_that_cannot_keep_a_record_still_runs(
    e2b: tuple[object, Client], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its stream gives its result; only a stream E2B lost then has no verdict. Here its
    records folder can't be made, even by root: a link to nowhere is in the way."""
    box, client = e2b
    (tmp_path / 'link').symlink_to(tmp_path / 'nowhere')
    monkeypatch.setattr(sys.modules[OUTPUT], 'RECORDS', str(tmp_path / 'link' / 'records'))
    command, counter = _counted(tmp_path)
    assert box.exec(command, timeout=30) == ExecResult(3, 'out\nerr\n')
    client.plan = ['drop:0.1']
    with pytest.raises(SandboxError, match='record is incomplete'):
        box.exec(command, timeout=30)
    assert counter.read_text() == 'run\nrun\n'
