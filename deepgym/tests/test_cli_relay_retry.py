"""How the host sends a call the sandbox provider lost again, on a stand-in clock: the waits
between sends, the window they keep to, the one warning a lost call gets, and the polls of a
run due to stop, which it sends once, as the supervisor's 20 s to stop the CLI decide the
run's verdict."""

import base64
import json
import logging
import shlex
from collections.abc import Callable

import pytest

from deepgym import cli_relay_retry, cli_runtime
from deepgym._cli_worker import UNPOLLED_S
from deepgym.exceptions import SandboxError, is_infrastructure_failure
from deepgym.sandboxes import ExecResult
from deepgym.session import SandboxBackend, failure_result
from tests.test_cli_runtime import request
from tests.test_sandboxes import _USERS, FakeSandbox


class _Clock:
    """Time that moves only when the code under test sleeps; *waits* keeps each sleep."""

    def __init__(self) -> None:
        self.now = 0.0
        self.waits: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def time(self) -> float:  # the host's wall clock, which never drifts from it
        return self.now

    def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)
        self.now += seconds


def test_a_lost_relay_call_is_sent_again_with_doubling_waits_until_its_window_runs_out(
    monkeypatch, caplog
) -> None:
    clock = _Clock()
    monkeypatch.setattr(cli_relay_retry, 'time', clock)
    sent: list[float] = []

    def lost() -> None:
        sent.append(clock.now)
        assert clock.now < 3600, 'still sent again after an hour'
        raise ConnectionResetError('stand-in transport failure')

    debug = caplog.at_level(logging.DEBUG, 'deepgym.cli_relay_retry')
    with debug, pytest.raises(SandboxError, match='for up to 60 s') as ended:  # as the docs say
        cli_relay_retry.again('the read of request 0', lost)
    assert is_infrastructure_failure(ended.value)  # no verdict
    assert clock.waits == [0.5, 1, 2, 4] + [5] * (len(clock.waits) - 4)
    window, longest = cli_relay_retry.RETRY_S, cli_relay_retry._LONGEST_WAIT_S
    assert sent[-1] <= window < sent[-1] + longest  # the last resend is in the window
    resent = (
        'Sending the read of request 0 again: the sandbox provider lost it '
        '(ConnectionResetError: stand-in transport failure)'
    )
    logged = [(record.levelno, record.message) for record in caplog.records]
    assert logged == [(logging.WARNING, resent)] + [(logging.DEBUG, resent)] * (len(sent) - 2)
    # The CLI supervisor stops a run whose host goes UNPOLLED_S without a poll, and a poll
    # sent again must land before that.
    assert window + longest < UNPOLLED_S


def test_a_lost_call_is_not_sent_again_after_its_until(monkeypatch) -> None:
    clock = _Clock()
    monkeypatch.setattr(cli_relay_retry, 'time', clock)
    sent: list[float] = []

    def lost() -> None:
        sent.append(clock.now)
        raise ConnectionResetError('stand-in transport failure')

    with pytest.raises(ConnectionResetError):  # the provider's failure, as from a call sent once
        cli_relay_retry.again('the poll', lost, until=2)
    assert sent == [0, 0.5, 1.5]  # the next would start at 3.5


_RUNNING = {'data': '', 'status': None, 'alive': True, 'started': True}
_EVENT = {**_RUNNING, 'data': base64.b64encode(b'{"type":"assistant"}\n').decode()}
_STOPPED = {**_RUNNING, 'status': {'exit_code': -15, 'stop_reason': None}, 'alive': False}
Answer = Callable[[float], dict | Exception]  # a poll's packet, or its failure, by when it is sent


def _run_cli(monkeypatch: pytest.MonkeyPatch, answer: Answer, timeout: float) -> Exception:
    """What a CLI run raises on the stand-in clock, a budget stopping it at its first event."""
    clock = _Clock()
    monkeypatch.setattr(cli_runtime, 'time', clock)
    monkeypatch.setattr(cli_relay_retry, 'time', clock)
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    run = backend.exec_trusted

    def execute(command: str, timeout: int) -> ExecResult:
        if shlex.quote(cli_runtime._POLL) not in command:
            return run(command, timeout)
        if isinstance(packet := answer(clock.now), Exception):
            raise packet
        return ExecResult(0, json.dumps(packet))

    monkeypatch.setattr(backend, 'exec_trusted', execute)
    with pytest.raises(SandboxError) as raised:
        backend.run_cli(request(timeout=timeout), lambda event: 'turn_budget')
    return raised.value


@pytest.mark.parametrize(
    ('before', 'lost_from', 'timeout'),
    [(_RUNNING, 9.0, 10), (_EVENT, 0.1, 300)],
    ids=['from-before-the-deadline', 'from-a-budget-stop'],
)
def test_polls_lost_past_the_grace_of_a_run_due_to_stop_leave_it_with_no_verdict(
    monkeypatch, before: dict, lost_from: float, timeout: float
) -> None:
    def answer(now: float) -> dict | Exception:
        if now < lost_from:
            return before
        if now < lost_from + 25:  # past the 20 s the supervisor has to stop the CLI
            return ConnectionResetError('stand-in transport failure')
        return _STOPPED  # what a poll sent again would read at last

    raised = _run_cli(monkeypatch, answer, timeout)
    assert str(raised).splitlines()[0] == 'stand-in transport failure'  # the provider's text
    assert failure_result(raised, 'fake').has_verdict is False


def test_a_supervisor_whose_polls_show_it_did_not_stop_in_its_grace_is_scored(monkeypatch) -> None:
    raised = _run_cli(monkeypatch, lambda now: _RUNNING, 10)
    assert (
        str(raised).splitlines()[0] == 'CLI supervisor did not finish before its cleanup deadline'
    )
    assert failure_result(raised, 'fake').has_verdict is True  # the policy's 0
