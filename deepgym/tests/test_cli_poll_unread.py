"""A CLI poll the host cannot read. No supervisor or poll prints one: only root in the sandbox (a
python3 replaced, say) or a sandbox provider that garbled the output makes it. It has no verdict
while nothing the policy did can be why, and is the scored malformed-status failure once it may
be, never an error of no known kind, which `deepgym screen` records as a setup error."""

import base64
import json

import pytest

from deepgym import cli_runtime
from deepgym.agents import Budget, ClaudeCodeAgent
from deepgym.agents.base import play_episode
from deepgym.exceptions import SandboxError, SandboxUnreachableError
from deepgym.models import Action, MultiTurnEnvironment
from deepgym.sandboxes import ExecResult
from deepgym.session import SandboxBackend, Session
from tests.test_cli_runtime import _session, request
from tests.test_sandboxes import _USERS, FakeSandbox


def _packet(printed: bytes = b'', status: dict | None = None, **changes: object) -> str:
    """What a poll prints: the output since the last one, and the run's state."""
    data = base64.b64encode(printed).decode()
    packet = {'data': data, 'status': status, 'alive': status is None, 'started': True}
    return json.dumps(packet | changes)


_ANSWER = {'claimed': [], 'refused': [], 'gone': [], 'failed': [], 'full': False}
_UNREAD = {  # what came back, and the relay's part that the poll ran
    'not JSON': ('garbage', ''),
    'nothing': ('', ''),
    'not an object': ('[]', ''),
    'nested past what Python reads': ('[' * 100_000 + ']' * 100_000, ''),
    'no data': (json.dumps({'status': None, 'alive': True, 'started': True}), ''),
    'a field more': (_packet(extra=1), ''),
    'data not base64': (_packet(data='a'), ''),
    'data with a character base64 has not': (_packet(data='Y!Q=='), ''),  # lax reading drops it
    'data not text': (_packet(data=5), ''),
    'a line more': (f'{_packet()}\n{_packet()}', ''),
    'no relay line': (_packet(), 'print(1)'),
    'a relay line not its shape': (f'{_packet()}\n{json.dumps(_ANSWER | {"gone": 5})}', 'x'),
}


class _Printed:
    """A sandbox whose polls print *outputs* in turn, then the last one again."""

    def __init__(self, *outputs: str) -> None:
        self._outputs = list(outputs)

    def exec_trusted(self, command: str, timeout: int) -> ExecResult:
        return ExecResult(0, self._outputs.pop(0) if len(self._outputs) > 1 else self._outputs[0])


@pytest.mark.parametrize(('printed', 'relay'), _UNREAD.values(), ids=_UNREAD)
def test_what_no_poll_prints_is_refused(printed: str, relay: str) -> None:
    with pytest.raises(ValueError):
        cli_runtime._poll(_Printed(printed), '/run', 0, relay)


def test_what_a_poll_and_its_relay_part_print_is_read() -> None:
    read = cli_runtime._poll(_Printed(f'{_packet(b"hi")}\n{json.dumps(_ANSWER)}'), '/run', 0, 'x')
    assert (read['data'], read['relay']) == (base64.b64encode(b'hi').decode(), _ANSWER)


def _unread(monkeypatch: pytest.MonkeyPatch, *printed: str) -> SandboxBackend:
    """A sandbox whose polls print *printed* in turn, then a run that ended."""
    polls = _Printed(*printed, _packet(status={'exit_code': 0, 'stop_reason': None}))
    real = cli_runtime._poll
    monkeypatch.setattr(cli_runtime, '_poll', lambda backend, *args: real(polls, *args))
    monkeypatch.setattr(cli_runtime.time, 'sleep', lambda seconds: None)
    return SandboxBackend(FakeSandbox(False, [_USERS]))


def _ended(monkeypatch: pytest.MonkeyPatch, backend: SandboxBackend, acted: bool) -> SandboxError:
    """Run the CLI in *backend*, after a step when *acted*, and return what ended the run."""
    monkeypatch.setattr(backend, 'verify', lambda *args, **kwargs: pytest.fail('graded'))
    session = _session(backend)
    if acted:
        session.step(Action(action_type='bash', content='true'))
    with pytest.raises(SandboxError) as raised:
        session.run_cli(request(timeout=None), lambda event: None)
    assert session.score().has_verdict is not isinstance(raised.value, SandboxUnreachableError)
    return raised.value


_PLAIN = {name: printed for name, (printed, relay) in _UNREAD.items() if not relay}


@pytest.mark.parametrize('acted', [False, True], ids=['first-action', 'after-a-step'])
@pytest.mark.parametrize('printed', _PLAIN.values(), ids=_PLAIN)
def test_every_unread_poll_has_no_verdict_only_on_the_first_action(
    monkeypatch: pytest.MonkeyPatch, printed: str, acted: bool
) -> None:
    ended = _ended(monkeypatch, _unread(monkeypatch, printed), acted)
    assert isinstance(ended, SandboxUnreachableError) is not acted
    said = 'its status is malformed' if acted else 'poll could not be read'
    assert said in str(ended)


_BEFORE = {  # an earlier poll of the first action, and whether the unread one after it is scored
    'a-poll-before-the-cli-started': (_packet(started=False), False),
    'a-poll-that-saw-the-cli-start': (_packet(b'{"type": "system"}\n'), True),
    'a-poll-that-brought-output': (_packet(b'{"type": "system"}\n', started=False), True),
}


@pytest.mark.parametrize(('before', 'scored'), _BEFORE.values(), ids=_BEFORE)
def test_an_unread_poll_is_scored_once_the_cli_started(
    monkeypatch: pytest.MonkeyPatch, before: str, scored: bool
) -> None:
    ended = _ended(monkeypatch, _unread(monkeypatch, before, 'garbage'), acted=False)
    assert isinstance(ended, SandboxUnreachableError) is not scored


def test_an_agent_ends_its_run_at_an_unread_poll_with_a_judged_0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # It used to escape the agent as a ValueError, which no rule classifies.
    backend = _unread(monkeypatch, _packet(b'{"type": "system"}\n'), 'garbage')
    environment = MultiTurnEnvironment(
        task='task', cli_provider_egress=True, final_verifier_code='print(1)'
    )
    agent = ClaudeCodeAgent(model='m', api_key='fixture-key-0123', allow_model_credentials=True)
    result, grade = play_episode(Session(environment, backend), agent, task='t', budget=Budget())
    assert (result.termination_reason, result.error) == ('error', 'CliExecutionError')
    assert grade.has_verdict and grade.error_type == 'policy_sandbox_failure'
