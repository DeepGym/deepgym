"""When a Windows desktop session's agent has acted, against the stand-in Daytona in
windows_stand_in.py: for a desktop call, once its first action is sent (any but a wait, a
screenshot or done), as on every desktop (see test_desktop_first_action.py); for the capture,
once a step of its is on the record (Session._acted), the rule Linux's grading uses. Before,
a failure has no verdict; after, a provider failure the agent may have caused is its judged 0
(see test_windows_verdicts.py)."""

from collections.abc import Callable

import pytest

from deepgym import Action, ComputerUseEnvironment, DeepGym
from deepgym.agents.base import provider_failed
from deepgym.exceptions import ActionError, SandboxError, VerifierError
from tests.test_sandboxes import _LOCKDOWN_OK, _STARTED_OK, _daytona_client
from tests.test_windows_session import BAD_GATEWAY, _env
from tests.windows_stand_in import windows_client

daytona = pytest.importorskip('daytona')

CLICK = Action(action_type='click', x=5, y=6)


def _failing(error: Exception) -> Callable[..., None]:
    """A call that raises *error*."""

    def call(*args: object, **kwargs: object) -> None:
        raise error

    return call


def test_done_alone_is_acting_so_a_502_under_the_pack_is_judged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr('deepgym.sandboxes.daytona.windows._RETRY_S', -1.0)
    dg, client = windows_client(monkeypatch)
    with dg.session(_env()) as session:
        session.start()
        session.step(Action(action_type='done'))  # on the record, as on Linux
        client.boxes[0].answers['tar.exe'] = BAD_GATEWAY
        result = session.score()

    assert (result.has_verdict, result.error_type) == (True, 'capture_provider_failure')


def test_a_first_wait_sends_nothing_so_a_502_under_its_screen_has_no_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only an action sent to the desktop ends the window, and a wait sends nothing, though
    on the record it counts as acting for the capture (see the test above)."""
    dg, client = windows_client(monkeypatch)
    with dg.session(_env()) as session:
        session.start()
        client.boxes[0].computer_use.screenshot.take_compressed = _failing(BAD_GATEWAY)
        with pytest.raises(SandboxError) as raised:
            session.step(Action(action_type='wait', amount=1))
        result = session.score()

    assert (result.has_verdict, result.error_type) == (False, 'sandbox_error')
    assert provider_failed(raised.value)  # the agents leave it out too


def _first_click(dg: DeepGym, box: object, env: ComputerUseEnvironment, error: Exception) -> tuple:
    with dg.session(env) as session:
        session.start()
        box = box()
        box.computer_use.mouse.click = _failing(error)
        box.state = 'stopped'  # Daytona's record says it stopped: no eviction, no queue timeout
        with pytest.raises(SandboxError):
            session.step(CLICK)
        result = session.score()
    return result.has_verdict, result.error_type


@pytest.mark.parametrize(
    ('error', 'verdict'),
    [
        (BAD_GATEWAY, (True, 'desktop_action_failure')),  # under the first action sent
        (daytona.DaytonaError('sandbox not running'), (True, 'policy_sandbox_failure')),
    ],
    ids=['a 502', 'not running'],
)
def test_a_first_click_on_a_stopped_sandbox_counts_as_on_linux(
    monkeypatch: pytest.MonkeyPatch, error: Exception, verdict: tuple
) -> None:
    dg, client = _daytona_client(monkeypatch, _LOCKDOWN_OK, _STARTED_OK)
    linux_env = ComputerUseEnvironment(task='t', final_verifier_code='print(1)')

    def linux_box() -> object:
        box = client.boxes[0]
        box.computer_use.keyboard = None  # the Linux stand-in has no keyboard
        # The record Daytona keeps, which the Windows stand-in has: no eviction, no queue
        # timeout, and the state _first_click sets.
        box.refresh_data = lambda: None
        box.spot_evicted_at = box.queue_timed_out_at = None
        return box

    linux = _first_click(dg, linux_box, linux_env, error)
    dg, windows = windows_client(monkeypatch)

    assert linux == _first_click(dg, lambda: windows.boxes[0], _env(), error) == verdict


def test_a_first_drag_that_outruns_its_step_follows_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Linux drag that outruns its time is Daytona's call timing out under the first action
    sent: the agent's judged 0 on both."""
    dg, client = windows_client(monkeypatch)
    with dg.session(_env(timeout_per_step=1)) as session:
        session.start()
        client.boxes[0].finishes = False  # the drag's desktop task never reports back
        with pytest.raises(SandboxError, match='did not finish'):
            session.step(Action(action_type='drag', x=1, y=1, to_x=9, to_y=9))
        result = session.score()

    assert (result.has_verdict, result.error_type) == (True, 'desktop_action_failure')


def test_a_rejected_action_is_not_acting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('deepgym.sandboxes.daytona.windows._RETRY_S', -1.0)
    dg, client = windows_client(monkeypatch)
    with dg.session(_env()) as session:
        session.start()
        with pytest.raises(ActionError):
            session.step(Action(action_type='key', content='foo'))
        client.boxes[0].answers['tar.exe'] = BAD_GATEWAY  # the capture: nothing acted yet
        with pytest.raises(VerifierError, match='Could not capture'):
            session.score()


def test_an_action_the_desktop_rejects_after_acting_only_fails_that_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rejected = daytona.DaytonaError('invalid coordinates', status_code=500)  # the daemon's word
    dg, client = windows_client(monkeypatch)
    with dg.session(_env()) as session:
        session.start()
        session.step(CLICK)
        client.boxes[0].computer_use.mouse.click = _failing(rejected)
        with pytest.raises(ActionError, match='invalid coordinates'):
            session.step(Action(action_type='click', x=9999, y=8))
        assert not session.done


def test_a_provider_failure_the_agent_cannot_cause_stays_the_providers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The grader takes the reply after the bounded restore: nothing of the agent's there can
    fail it, so a 502 there has no verdict, as on Linux."""
    dg, client = windows_client(monkeypatch)
    with dg.session(_env()) as session:
        session.start()
        session.step(CLICK)
        session.reply('saved')
        create = client.linux.create

        def grader(params: object, timeout: float = 60) -> object:
            box = create(params, timeout)
            upload = box.fs.upload_file
            box.fs.upload_file = lambda data, path: (
                _failing(BAD_GATEWAY)() if data == b'saved' else upload(data, path)
            )
            return box

        client.linux.create = grader
        result = session.score()

    assert (result.has_verdict, result.error_type) == (False, 'sandbox_error')


def test_a_capture_that_fails_before_the_agent_acted_has_no_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dg, client = windows_client(monkeypatch)
    with dg.session(_env()) as session:
        session.start()
        client.boxes[0].answers['tar.exe'] = (1, 'C:\\deepgym\\x is a link to a folder')
        with pytest.raises(VerifierError, match='link to a folder'):
            session.score()
