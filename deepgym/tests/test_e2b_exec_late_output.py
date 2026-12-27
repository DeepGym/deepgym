"""E2B commands whose output is still arriving after they ended, as a long one is over a slow
line, on the stand-in SDK of e2b_exec_support.py: exec goes on reading it, and only what E2B
says of the command, or its exit code, makes it a timeout."""

import sys
import types
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from deepgym.sandboxes.protocol import ExecResult
from tests.e2b_clock import time
from tests.e2b_exec_support import (
    BAD_GATEWAY,
    Client,
    Handle,
    SlowError,
    UnreachableError,
    dropped,
    grace,
    open_e2b,
    watched,
)

GAVE_UP = SlowError('context deadline exceeded')


class _StillArriving(Handle):
    """A stream that goes on bringing output for 2 s after its command ended. Then it brings
    its end, or raises *lost* where that is set. Kind ``killed:S`` kills the script S seconds
    in, as something other than E2B can."""

    lost: Exception | None = None

    def wait(self, **heard: Callable[[str], None]) -> types.SimpleNamespace:
        if self._kind == 'connect':  # exec asks for the exit code, which E2B answers at once
            return super().wait()
        if self._kind == 'killed':
            time.sleep(self._seconds)
            self._process.kill_script()
        self._process.wait(self._timeout)
        for channel in ['on_stdout'] * 20 + ['on_stderr'] * 20:
            time.sleep(0.05)
            if channel in heard:
                heard[channel]('part of its output')
        if self.lost is not None:
            raise self.lost
        return self._process.result(printed=True)


@pytest.fixture
def e2b(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[tuple[object, Client]]:
    for opened in open_e2b(monkeypatch, tmp_path):
        monkeypatch.setattr(sys.modules[Handle.__module__], 'Handle', _StillArriving)
        yield opened


@pytest.mark.parametrize('answers', [[], [1.0]], ids=['reported-ended', 'no-answer'])
def test_output_still_arriving_after_its_command_ended_is_read_to_its_end(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch, answers: list[float]
) -> None:
    """A long output over a slow line goes on arriving long after its command ended. The
    stream is not lost while it does, whether E2B reports the command ended or leaves exec's
    question unanswered, so exec never needs the exit code, which E2B no longer holds."""
    box, client = e2b
    watched(box, monkeypatch, 0.5)
    client.forgets, client.answers = True, list(answers)
    assert box.exec('sleep 0.7; echo out; echo err >&2') == ExecResult(0, 'out\nerr\n')


@pytest.mark.parametrize(
    'lost',
    [None, dropped(), GAVE_UP],
    ids=['stream-end', 'dropped', 'sdk-deadline'],
)
def test_output_still_arriving_past_the_deadline_is_not_the_commands_timeout(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch, lost: Exception | None
) -> None:
    """The command ended in time, with an exit code of its own that a timeout has too, and E2B
    reported that before its deadline (1.5 s). Its output takes longer than that and than
    E2B's deadline for its stream (2 s) to arrive. Whatever ends the stream, the exit code
    stays the command's own, as E2B gave it."""
    box, client = e2b
    watched(box, monkeypatch, 0.2)
    grace(box, monkeypatch, 0.5)
    monkeypatch.setattr(_StillArriving, 'lost', lost)
    command = 'echo out; echo err >&2; exit 124'
    assert box.exec(command, timeout=1.5) == ExecResult(124, 'out\nerr\n')


@pytest.mark.parametrize(
    'answers',
    [[UnreachableError(BAD_GATEWAY)] * 15, [None, UnreachableError(BAD_GATEWAY)] * 15, [2.5]],
    ids=['no-answer', 'no-exit-code', 'one-question-hangs'],
)
def test_the_sdk_giving_up_on_late_output_is_no_timeout_while_e2b_has_not_answered(
    e2b: tuple[object, Client],
    monkeypatch: pytest.MonkeyPatch,
    answers: list[Exception | float | None],
) -> None:
    """The command ended at once, but when the SDK gives up on its stream at the stream's own
    deadline (2 s), its output is still arriving and E2B has not said that it ended, or not
    with which exit code. That says nothing of the command: exec asks until E2B answers."""
    box, client = e2b
    watched(box, monkeypatch, 0.2)
    grace(box, monkeypatch, 0.5)
    monkeypatch.setattr(_StillArriving, 'lost', GAVE_UP)
    client.answers = list(answers)
    assert box.exec('echo out; exit 3', timeout=1.5) == ExecResult(3, 'out\n')


@pytest.mark.parametrize(
    ('lost', 'answers'),
    [(GAVE_UP, []), (dropped(), [UnreachableError(BAD_GATEWAY)] * 8)],
    ids=['reported-in-time', 'dropped'],
)
def test_a_script_killed_in_time_is_no_timeout_when_its_output_is_late(
    e2b: tuple[object, Client],
    monkeypatch: pytest.MonkeyPatch,
    lost: Exception,
    answers: list[Exception],
) -> None:
    """A script E2B kills at its stream's deadline (2 s) has the exit code -1 too. This one was
    killed long before: E2B said so then, or it says so only after that deadline, but the
    stream was dropped, not given up on there."""
    box, client = e2b
    watched(box, monkeypatch, 0.5)  # first asked once the output is arriving
    grace(box, monkeypatch, 0.5)
    monkeypatch.setattr(_StillArriving, 'lost', lost)
    client.plan, client.answers = ['killed:0.1'], list(answers)
    command = 'sleep 0.3; echo out; echo err >&2'
    assert box.exec(command, timeout=1.5) == ExecResult(-1, 'out\nerr\n')
