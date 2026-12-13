"""What a display command that fails or outruns its deadline means on an E2B desktop, on the
stand-in E2B SDK of test_e2b_desktop.py. The agent's own user runs the display there, so the
rule is a Windows desktop's (see test_windows_acted.py): no verdict before the agent acted,
and after, its judged 0 named ``desktop_action_failure``, which ``deepgym screen`` counts as
unknown, not as a miss. A screenshot that exits 0 but prints no whole PNG counts the same."""

import base64
import sys

import pytest

from deepgym import Action, ComputerUseEnvironment
from deepgym.agents.base import provider_failed
from deepgym.exceptions import SandboxError
from deepgym.sandbox import error_result
from deepgym.sandboxes.protocol import ExecResult
from deepgym.screen_attempt import ScreenAttempt
from tests.test_e2b_desktop import _CAPTURE, _LOCK, _PNG, _START, Desktop, desktop  # noqa: F401
from tests.test_sandboxes import FakeSandbox

SCREEN = 'scrot --pointer'
FAILURES = ['exit', 'timeout']
# What a failed display command prints: an exit 1, or a screenshot's exit 0 with a capture cut
# short or a line scrot wrote to stderr after it, as E2B returns stdout and then stderr.
ANSWERS = {
    'exit': ExecResult(1, "Can't open display: :0"),
    'truncated_png': ExecResult(0, base64.b64encode(b'\x89PNG\r\n\x1a\ncut short').decode()),
    'stderr_after_png': ExecResult(0, f'{_PNG}\nscrot: a warning'),
}
SCREEN_FAILURES = [*FAILURES, 'truncated_png', 'stderr_after_png']
CLICK = Action(action_type='click', x=1, y=1)


def _cases(needle: str) -> list[tuple[str, str]]:
    """Each failure of the command with *needle* in it, then each of the screenshot."""
    return [(needle, failure) for failure in FAILURES] + [(SCREEN, f) for f in SCREEN_FAILURES]


def _fail(monkeypatch: pytest.MonkeyPatch, fake: FakeSandbox, needle: str, failure: str) -> None:
    """Make each command with *needle* in it outrun its deadline (*failure* 'timeout') or
    print its answer in :data:`ANSWERS`."""
    answer = fake.exec

    def exec_(command: str, **kwargs: object) -> ExecResult:
        if needle not in command:
            return answer(command, **kwargs)
        if failure == 'timeout':
            raise sys.modules['e2b'].TimeoutException('the command outran its deadline')
        return ANSWERS[failure]

    monkeypatch.setattr(fake, 'exec', exec_)


@pytest.mark.parametrize(('needle', 'failure'), _cases('xdotool type'))
def test_a_display_command_that_fails_after_the_agent_acted_is_its_judged_0(
    desktop: Desktop,  # noqa: F811 - the fixture imported above
    monkeypatch: pytest.MonkeyPatch,
    needle: str,
    failure: str,
) -> None:
    dg, fake, _ = desktop
    fake.answers.extend([_LOCK, _START, _CAPTURE])
    with dg.session(ComputerUseEnvironment(task='t')) as session:
        session.start()
        session.step(CLICK)
        _fail(monkeypatch, fake, needle, failure)  # the next action, or its screen
        with pytest.raises(SandboxError) as raised:
            session.step(Action(action_type='type', content='x'))
        result = session.score()

    assert (result.has_verdict, result.error_type) == (True, 'desktop_action_failure')
    assert not provider_failed(raised.value)  # the agents judge it too
    attempt = ScreenAttempt.from_result(result, 't')
    assert (attempt.score, attempt.reason) == (None, 'desktop_action_failure')


@pytest.mark.parametrize(('needle', 'failure'), _cases('xdotool mousemove'))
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


@pytest.mark.parametrize('failure', SCREEN_FAILURES)
def test_a_first_screen_that_fails_has_no_verdict(
    desktop: Desktop,  # noqa: F811 - the fixture imported above
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    dg, fake, _ = desktop
    fake.answers.extend([_LOCK, _START])
    _fail(monkeypatch, fake, SCREEN, failure)
    with pytest.raises(SandboxError) as raised:
        with dg.session(ComputerUseEnvironment(task='t')) as session:
            session.start()

    assert provider_failed(raised.value) and not error_result(raised.value).has_verdict
    assert fake.deleted
