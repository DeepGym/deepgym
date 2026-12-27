"""Which failures of a Windows desktop session (os='windows') are the agent's judged 0 and which
have no verdict, against the stand-in Daytona in windows_stand_in.py. The agent is an
administrator in the Windows sandbox and can break Daytona's toolbox, so once it has acted, a
provider failure under the capture or the restore is its own, where Linux masks it; one under
a desktop call is its own from its first action, as on every desktop
(test_desktop_first_action.py). What Daytona's records prove stays as on Linux. When it has
acted is test_windows_acted.py's."""

import pickle
import types
from collections.abc import Callable

import pytest

from deepgym import Action, DeepGym, MultiTurnEnvironment
from deepgym.agents.base import provider_failed
from deepgym.exceptions import PolicyProviderError, SandboxError
from deepgym.models import RunResult
from deepgym.screen import ScreenAttempt
from deepgym.session import VerifierUploadError
from deepgym.workdir_unpack import LIMIT_EXIT
from tests.test_windows_session import BAD_GATEWAY, UNPACK, _env
from tests.windows_stand_in import ARCHIVE, windows_client

daytona = pytest.importorskip('daytona')

CLICK = Action(action_type='click', x=7, y=8)
EVICTED = daytona.DaytonaError('sandbox gone')


def _failing(error: Exception) -> Callable[..., None]:
    """A call that raises *error*."""

    def call(*args: object, **kwargs: object) -> None:
        raise error

    return call


def _grader_fails(client: object, needle: str, answer: tuple[int, str] | Exception) -> None:
    """Make the next grader answer a command that holds *needle* with *answer*, an exit code
    and what it printed, or raise it; the needle 'archive' fails the archive's upload."""
    create = client.linux.create

    def failing(params: object, timeout: float = 60) -> object:
        box = create(params, timeout)
        run, upload = box.process.exec, box.fs.upload_file

        def exec_(command: str, **kwargs: object) -> object:
            if needle not in command:
                return run(command, **kwargs)
            if isinstance(answer, Exception):
                raise answer
            return types.SimpleNamespace(exit_code=answer[0], result=answer[1])

        def upload_file(data: bytes, path: str) -> None:
            if needle == 'archive' and data == client.boxes[0].files.get(ARCHIVE):
                raise answer
            upload(data, path)

        box.process.exec, box.fs.upload_file = exec_, upload_file
        return box

    client.linux.create = failing


def _answers(needle: str, answer: tuple[int, str] | Exception) -> Callable[..., None]:
    return lambda client, monkeypatch: client.boxes[0].answers.update({needle: answer})


def _died(client: object, monkeypatch: pytest.MonkeyPatch) -> None:
    box = client.boxes[0]
    box.state = 'stopped'  # as a sandbox whose agent shut it down
    box.answers['Disable-LocalUser'] = daytona.DaytonaError('sandbox not running')


def _grown(client: object, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pack 10 bytes, then hand back 1,000 over a 100 byte bound, as a task the agent left
    running would by growing the archive after the pack printed its size."""
    monkeypatch.setattr('deepgym.windows_session._MAX_ARCHIVE_BYTES', 100)
    client.boxes[0].answers['tar.exe'] = (0, '10\r\n')
    client.boxes[0].files[ARCHIVE] = b'x' * 1000


LINK = (1, 'C:\\deepgym\\x is a link to a folder')
POLICY, PROVIDER = 'policy_sandbox_failure', 'capture_provider_failure'
# Every capture or restore that fails after the agent acted is its judged 0, whatever failed:
# its own doing, or a provider failure it may have caused, which is named apart.
CAPTURE_FAULTS = {
    'a folder link': (_answers('tar.exe', LINK), POLICY, False),
    'a process that will not stop': (_answers('Disable-LocalUser', (1, 'still running')), POLICY,
                                     False),
    'a 502 under the pack': (_answers('tar.exe', BAD_GATEWAY), PROVIDER, False),
    'a 502 under the stop': (_answers('Disable-LocalUser', BAD_GATEWAY), PROVIDER, False),
    'packed over the bound': (_answers('tar.exe', (0, '999999999999\r\n')), POLICY, True),
    'grown over the bound': (_grown, POLICY, True),
    'the sandbox died': (_died, POLICY, False),
    'the grader refusing the archive': (
        lambda client, monkeypatch: _grader_fails(client, UNPACK, (1, 'a link')), POLICY, False),
    'an archive past the unpack limits': (
        lambda client, monkeypatch: _grader_fails(client, UNPACK, (LIMIT_EXIT, 'it unpacks to')),
        POLICY, True),
    'a 502 under the archive upload': (
        lambda client, monkeypatch: _grader_fails(client, 'archive', BAD_GATEWAY), PROVIDER,
        False),
    'a 502 under the unpack': (
        lambda client, monkeypatch: _grader_fails(client, UNPACK, BAD_GATEWAY), PROVIDER, False),
}  # fmt: skip


@pytest.mark.parametrize('fault', list(CAPTURE_FAULTS))
def test_a_capture_that_fails_after_the_agent_acted_is_its_judged_0(
    monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    monkeypatch.setattr('deepgym.sandboxes.daytona.windows._RETRY_S', -1.0)
    setup, kind, truncated = CAPTURE_FAULTS[fault]
    dg, client = windows_client(monkeypatch)
    with dg.session(_env()) as session:
        session.start()
        setup(client, monkeypatch)
        session.step(Action(action_type='click', x=5, y=6))
        result = session.score()

    assert (result.score, result.has_verdict) == (0.0, True), result.output
    assert (result.error_type, result.truncated) == (kind, truncated)
    assert (result.metrics == {'failure_kind': 'HTTP 502'}) is (kind == PROVIDER)


def test_a_charged_failure_survives_pickling() -> None:
    charged = PolicyProviderError('pack failed: down', 'capture_provider_failure', 'HTTP 502')
    copy = pickle.loads(pickle.dumps(charged))  # made here, never data from elsewhere

    assert (str(copy), copy.kind) == ('pack failed: down', 'capture_provider_failure')
    assert copy.behind == 'HTTP 502'


def test_a_grader_that_cannot_start_is_the_providers_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dg, client = windows_client(monkeypatch)
    with dg.session(_env()) as session:
        session.start()
        session.step(Action(action_type='click', x=5, y=6))
        client.linux.create = _failing(BAD_GATEWAY)
        with pytest.raises(SandboxError, match='Daytona failed'):
            session.score()


def test_a_capture_failure_keeps_a_step_limit_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    dg, client = windows_client(monkeypatch)
    with dg.session(_env(max_steps=1)) as session:
        session.start()
        client.boxes[0].answers['tar.exe'] = LINK
        session.step(Action(action_type='click', x=5, y=6))
        result = session.score()

    assert (result.has_verdict, result.truncated) == (True, True)


def test_an_archive_exactly_at_the_bound_is_graded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('deepgym.windows_session._MAX_ARCHIVE_BYTES', 100)
    dg, client = windows_client(monkeypatch)
    with dg.session(_env()) as session:
        session.start()
        box = client.boxes[0]
        box.answers['tar.exe'] = (0, 'tar.exe: a warning\r\n100\r\n')  # the size comes last
        box.files[ARCHIVE] = b'x' * 100
        session.step(Action(action_type='click', x=5, y=6))
        result = session.score()

    assert result.passed, result.output


def test_another_failed_verifier_upload_is_not_truncated(monkeypatch: pytest.MonkeyPatch) -> None:
    env = MultiTurnEnvironment(task='t', final_verifier_code='print(1)')
    with DeepGym(mode='local').session(env) as session:
        session.start()
        session.step(Action(action_type='bash', content='true'))
        monkeypatch.setattr(session._backend, 'verify', _failing(VerifierUploadError('full')))
        result = session.score()

    assert (result.has_verdict, result.error_type, result.truncated) == (True, POLICY, False)


# Once the agent has applied an action, a click, key or screenshot the provider fails is its
# judged 0 too, under a kind of its own, since the provider may have failed on its own.
@pytest.mark.parametrize(
    ('device', 'call', 'action', 'error', 'kind'),
    [
        ('mouse', 'click', CLICK, BAD_GATEWAY, 'desktop_action_failure'),
        ('keyboard', 'press', Action(action_type='key', content='enter'), BAD_GATEWAY,
         'desktop_action_failure'),
        ('screenshot', 'take_compressed', CLICK, BAD_GATEWAY, 'desktop_action_failure'),
        # Not the provider's failure: the agent's 0 as on Linux, whenever it comes.
        ('mouse', 'click', CLICK, daytona.DaytonaError('sandbox not running'), POLICY),
    ],
)  # fmt: skip
def test_a_desktop_call_that_fails_after_the_agent_acted_is_its_judged_0(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    call: str,
    action: Action,
    error: Exception,
    kind: str,
) -> None:
    dg, client = windows_client(monkeypatch)
    with dg.session(_env()) as session:
        session.start()
        session.step(Action(action_type='click', x=5, y=6))
        setattr(getattr(client.boxes[0].computer_use, device), call, _failing(error))
        with pytest.raises(SandboxError, match=str(error)) as raised:
            session.step(action)
        result = session.score()

    assert (result.score, result.has_verdict) == (0.0, True), result.output
    assert result.error_type == kind
    # The agents read it as the policy's too, so their episode ends in 'error', which is scored,
    # not 'provider_error', which abandons the session with no verdict.
    assert not provider_failed(raised.value)


def _evicted_under_the_stop(client: object) -> None:
    client.boxes[0].answers['Disable-LocalUser'] = EVICTED


def _evicted_under_a_click(client: object) -> None:
    client.boxes[0].computer_use.mouse.click = _failing(BAD_GATEWAY)


def _evicted_under_a_screenshot(client: object) -> None:
    client.boxes[0].computer_use.screenshot.take_compressed = _failing(BAD_GATEWAY)


# Daytona's own record of an eviction is proof the agent can't fake: that stays the provider's,
# with no verdict, as on Linux (DaytonaSandbox._raise_if_stopped, then failure_result).
@pytest.mark.parametrize(
    ('record', 'evicted'),
    [
        ('spot_evicted_at', _evicted_under_the_stop),
        ('spot_evicted_at', _evicted_under_a_click),
        ('spot_evicted_at', _evicted_under_a_screenshot),
        ('queue_timed_out_at', _evicted_under_the_stop),
    ],
)
def test_an_eviction_after_the_agent_acted_has_no_verdict(
    monkeypatch: pytest.MonkeyPatch, record: str, evicted: Callable[[object], None]
) -> None:
    dg, client = windows_client(monkeypatch)
    with dg.session(_env()) as session:
        session.start()
        session.step(Action(action_type='click', x=5, y=6))
        setattr(client.boxes[0], record, '2026-12-07T00:00:00Z')
        evicted(client)
        try:
            session.step(CLICK)
        except Exception as exc:
            assert provider_failed(exc)
        result = session.score()

    assert (result.has_verdict, result.error_type) == (False, 'sandbox_error')


@pytest.mark.parametrize('kind', ['desktop_action_failure', 'capture_provider_failure'])
def test_the_difficulty_screen_counts_a_charged_provider_failure_as_unknown(kind: str) -> None:
    result = RunResult(
        score=0, passed=False, output='down', stderr='', exit_code=1, execution_time_ms=5,
        sandbox_id='windows-box', error_type=kind,
    )  # fmt: skip
    attempt = ScreenAttempt.from_result(result, 't')

    assert result.has_verdict  # a judged 0 in training
    assert (attempt.score, attempt.reason) == (None, kind)
