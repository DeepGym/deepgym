"""How the host relay sends a call the sandbox provider lost again, on a stand-in clock: the
waits between sends, the window they keep to, and the one log line each resend gets."""

import pytest

from deepgym import cli_relay_retry
from deepgym._cli_worker import UNPOLLED_S
from deepgym.exceptions import SandboxError, is_infrastructure_failure


class _Clock:
    """Time that moves only when the code under test sleeps; *waits* keeps each sleep."""

    def __init__(self) -> None:
        self.now = 0.0
        self.waits: list[float] = []

    def monotonic(self) -> float:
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

    with pytest.raises(SandboxError, match='for up to 60 s') as ended:  # as the docs say
        cli_relay_retry.again('the read of request 0', lost)
    assert is_infrastructure_failure(ended.value)  # no verdict
    assert clock.waits == [0.5, 1, 2, 4] + [5] * (len(clock.waits) - 4)
    window, longest = cli_relay_retry.RETRY_S, cli_relay_retry._LONGEST_WAIT_S
    assert sent[-1] <= window < sent[-1] + longest  # the last resend is in the window
    resent = (
        'The relay sends the read of request 0 again: the sandbox provider lost it '
        '(ConnectionResetError: stand-in transport failure)'
    )
    assert caplog.messages == [resent] * (len(sent) - 1)
    # The CLI supervisor stops a run whose host goes UNPOLLED_S without a poll, and a poll
    # sent again must land before that.
    assert window + longest < UNPOLLED_S
