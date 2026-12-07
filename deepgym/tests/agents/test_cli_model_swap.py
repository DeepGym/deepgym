"""A CLI reply from another model than the one requested, through the real runtime: it keeps
its no verdict only before the policy's first action, on its first action before any model
output. Later the agent's processes can make the CLI print a line naming any model, and its
content can set off a real swap (a provider's safety reroute), which the host relay can't tell
from a proxy's, nor its calls from the CLI's."""

import base64
import json
import socketserver
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym import cli_runtime
from deepgym.agents.base import Budget
from deepgym.agents.cli import ClaudeCodeAgent
from deepgym.models import Action
from tests.agents.test_cli import reply
from tests.agents.test_cli_relay_agent import SECRET, _Recorded, _session
from tests.agents.test_cli_reply import packet, prints
from tests.cli_relay_stand_ins import Respond, polled
from tests.test_cli_runtime import _eventually

REQUESTED, OTHER = 'claude-opus-5-5', 'claude-sonnet-5-5'


def _replies(*models: str) -> list[dict]:
    """One Claude Code reply by each of *models*, in order."""
    return [reply(f'msg_{number}', model) for number, model in enumerate(models)]


@pytest.mark.parametrize(
    ('acted', 'ending', 'verdict'),
    [(False, 'model_mismatch', False), (True, 'error', True)],
    ids=['first-action', 'after-a-step'],
)
def test_a_first_reply_from_another_model_is_ours_only_on_the_first_action(
    monkeypatch: pytest.MonkeyPatch, bare_host: Path, acted: bool, ending: str, verdict: bool
) -> None:
    # A process an earlier step left running can print the line before the model's first reply.
    session = _session(_Recorded())
    observation = session.start()
    if acted:
        session.step(Action(action_type='bash', content='true'))
    prints(monkeypatch, _replies(OTHER))
    agent = ClaudeCodeAgent(model=REQUESTED, api_key=SECRET, allow_model_credentials=True)
    result = agent.run(session, observation, task='task', budget=Budget())
    answered = f'Requested model {REQUESTED}, but {OTHER} answered'
    assert (result.termination_reason, result.error) == (ending, answered)
    assert session.score().has_verdict is verdict


def _swapping() -> Respond:
    """A model API that answers a call for the requested model with another one, as a proxy
    or the provider's safety system can: its stream's first event names the model answering."""
    started = json.dumps({'type': 'message_start', 'message': {'id': 'msg_0', 'model': OTHER}})
    body = f'event: message_start\ndata: {started}\n\n'.encode()

    def respond(handler: socketserver.StreamRequestHandler) -> None:
        head = b'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: %d\r\n\r\n'
        handler.wfile.write(head % len(body) + body)

    return respond


_RELAYED = {  # an earlier step first, the replies the CLI prints, how the run ends, a verdict
    # Before the policy's first action: the proxy's or the provider's swap, never the policy's.
    'a-swap-before-the-first-action': (False, (OTHER,), 'model_mismatch', False),
    # The swap the relay passed on is real, but the agent's content may have set it off.
    'a-swap-after-the-models-output': (False, (REQUESTED, OTHER), 'error', True),
    'a-swap-of-the-first-reply-after-a-step': (True, (OTHER,), 'error', True),
}


@pytest.mark.parametrize(('acted', 'models', 'ending', 'verdict'), _RELAYED.values(), ids=_RELAYED)
def test_a_swap_the_relay_passed_on_has_no_verdict_only_before_the_first_action(
    monkeypatch: pytest.MonkeyPatch,
    bare_host: Path,
    serve: Callable[[Respond], object],
    acted: bool,
    models: tuple[str, ...],
    ending: str,
    verdict: bool,
) -> None:
    monkeypatch.setenv('ANTHROPIC_BASE_URL', serve(_swapping()).url)
    monkeypatch.setenv('CLAUDE_CODE_OAUTH_TOKEN', SECRET)
    sandbox = _Recorded()
    head = {'method': 'POST', 'target': '/v1/messages', 'headers': [['Host', '127.0.0.1']]}
    asked = json.dumps({'model': REQUESTED, 'stream': True}).encode()
    request = base64.b64encode(json.dumps(head).encode() + b'\n' + asked).decode()
    sandbox.answers.insert(0, ('.taken', request))  # what the forward reads back
    session = _session(sandbox)
    observation = session.start()
    if acted:
        session.step(Action(action_type='bash', content='true'))
    running = {'data': '', 'status': None, 'alive': True, 'started': True}
    polls = iter([{**running, 'relay': polled(claimed=[['0', 40]])}])

    def poll(*args: object) -> dict:
        # The replies come once the response reached the sandbox, as the CLI prints them then.
        if (first := next(polls, None)) is not None:
            return first
        assert _eventually(lambda: any(path.endswith('/0.1') for path in sandbox.files))
        return packet(_replies(*models), {'exit_code': 0, 'stop_reason': None}, alive=False)

    monkeypatch.setattr(cli_runtime, '_poll', poll)
    agent = ClaudeCodeAgent(model=REQUESTED, host_relay=True)
    result = agent.run(session, observation, task='task', budget=Budget())
    assert result.termination_reason == ending
    assert session.score().has_verdict is verdict
