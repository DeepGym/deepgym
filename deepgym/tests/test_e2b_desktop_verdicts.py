"""What a display command that fails or outruns its deadline means on an E2B desktop, on the
stand-in E2B SDK of test_e2b_desktop.py. The agent's own user runs the display there, so the
rule is a Windows desktop's (see test_windows_acted.py): no verdict before the agent acted,
and after, its judged 0 named ``desktop_action_failure``, which ``deepgym screen`` counts as
unknown, not as a miss."""

import sys

import pytest

from deepgym import Action, ComputerUseEnvironment
from deepgym.agents.base import provider_failed
from deepgym.exceptions import SandboxError
from deepgym.sandbox import error_result
from deepgym.sandboxes.protocol import ExecResult
from deepgym.screen_attempt import ScreenAttempt
from tests.test_e2b_desktop import _CAPTURE, _LOCK, _START, Desktop, desktop  # noqa: F401
from tests.test_sandboxes import FakeSandbox

FAILURES = ['exit', 'timeout']
CLICK = Action(action_type='click', x=1, y=1)


def _fail(monkeypatch: pytest.MonkeyPatch, fake: FakeSandbox, needle: str, failure: str) -> None:
    """Make each command with *needle* in it exit 1 (*failure* 'exit') or outrun its deadline."""
    answer = fake.exec

    def exec_(command: str, **kwargs: object) -> ExecResult:
        if needle not in command:
            return answer(command, **kwargs)
        if failure == 'timeout':
            raise sys.modules['e2b'].TimeoutException('the command outran its deadline')
        return ExecResult(1, "Can't open display: :0")

    monkeypatch.setattr(fake, 'exec', exec_)


@pytest.mark.parametrize('failure', FAILURES)
def test_a_display_command_that_fails_after_the_agent_acted_is_its_judged_0(
    desktop: Desktop,  # noqa: F811 - the fixture imported above
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    dg, fake, _ = desktop
    fake.answers.extend([_LOCK, _START, _CAPTURE])
    _fail(monkeypatch, fake, 'xdotool type', failure)
    with dg.session(ComputerUseEnvironment(task='t')) as session:
        session.start()
        session.step(CLICK)
        with pytest.raises(SandboxError) as raised:
            session.step(Action(action_type='type', content='x'))
        result = session.score()

    assert (result.has_verdict, result.error_type) == (True, 'desktop_action_failure')
    assert not provider_failed(raised.value)  # the agents judge it too
    attempt = ScreenAttempt.from_result(result, 't')
    assert (attempt.score, attempt.reason) == (None, 'desktop_action_failure')


@pytest.mark.parametrize('failure', FAILURES)
@pytest.mark.parametrize('needle', ['xdotool mousemove', 'scrot --pointer'])
def test_a_display_command_that_fails_in_the_first_step_has_no_verdict(
    desktop: Desktop,  # noqa: F811 - the fixture imported above
    monkeypatch: pytest.MonkeyPatch,
    needle: str,
    failure: str,
) -> None:
    dg, fake, _ = desktop
    fake.answers.extend([_LOCK, _START, _CAPTURE])
    with dg.session(ComputerUseEnvironment(task='t')) as session:
        session.start()
        _fail(monkeypatch, fake, needle, failure)  # the first action, or its screen
        with pytest.raises(SandboxError) as raised:
            session.step(CLICK)
        result = session.score()

    assert (result.has_verdict, result.error_type) == (False, 'sandbox_error')
    assert provider_failed(raised.value)  # the agents give it no verdict either


@pytest.mark.parametrize('failure', FAILURES)
def test_a_first_screen_that_fails_has_no_verdict(
    desktop: Desktop,  # noqa: F811 - the fixture imported above
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    dg, fake, _ = desktop
    fake.answers.extend([_LOCK, _START])
    _fail(monkeypatch, fake, 'scrot --pointer', failure)
    with pytest.raises(SandboxError) as raised:
        with dg.session(ComputerUseEnvironment(task='t')) as session:
            session.start()

    assert provider_failed(raised.value) and not error_result(raised.value).has_verdict
    assert fake.deleted
