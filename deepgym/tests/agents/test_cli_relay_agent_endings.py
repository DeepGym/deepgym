"""How a CLI agent's run on the host relay ends: a relayed request never decides the verdict by
itself, a failure on the relay's side of the sandbox ends the run, and a relay that was full says
so in the trace."""

import base64
import json
import threading
import time
from itertools import count

import pytest

from deepgym import cli_relay_retry, cli_runtime
from deepgym.agents.base import Budget
from deepgym.agents.cli import ClaudeCodeAgent
from deepgym.cli_relay_exchange import _READ
from deepgym.exceptions import SandboxUnreachableError
from deepgym.models import Action
from deepgym.sandboxes import ExecResult
from tests.agents.test_cli_relay_agent import (
    CLAUDE,
    FIXTURES,
    SECRET,
    _finished,
    _Recorded,
    _session,
)
from tests.cli_relay_stand_ins import polled, unreachable_url
from tests.test_cli_runtime import _eventually


def test_a_failed_request_of_the_agent_own_leaves_the_verdict_to_the_cli(
    monkeypatch, bare_host
) -> None:
    # The agent can call the relay too. Its own request failing upstream, here on a model API
    # the host cannot reach, must not turn the run into one with no verdict.
    monkeypatch.setenv('ANTHROPIC_BASE_URL', unreachable_url())
    monkeypatch.setenv('CLAUDE_CODE_OAUTH_TOKEN', SECRET)
    sandbox = _Recorded()
    head = {'method': 'POST', 'target': '/v1/messages', 'headers': [['Host', '127.0.0.1']]}
    request = base64.b64encode(json.dumps(head).encode() + b'\n{}').decode()
    sandbox.answers.insert(0, ('.taken', request))  # what the forward reads back
    session = _session(sandbox)
    finished = _finished(CLAUDE)()
    claimed = polled(claimed=[['0', 40]])
    polls = iter([{'data': '', 'status': None, 'alive': True, 'started': True, 'relay': claimed}])

    def answers() -> list[bytes]:
        return [content for path, content in [*sandbox.files.items()] if path.endswith('/0.0')]

    def poll(*args: object) -> dict:
        if first := next(polls, None):
            return first
        assert _eventually(answers)  # the CLI does not end before
        return finished

    monkeypatch.setattr(cli_runtime, '_poll', poll)
    agent = ClaudeCodeAgent(model='claude-opus-5-5', host_relay=True)

    result = agent.run(session, session.start(), task='task', budget=Budget())

    assert result.termination_reason == 'completed', result.error
    assert session.score().has_verdict is True
    (answered,) = answers()
    assert b'"status": 502' in answered  # the caller alone got the failure


def test_a_relay_that_kept_a_request_waiting_says_so_in_the_trace(monkeypatch, bare_host) -> None:
    monkeypatch.setenv('CLAUDE_CODE_OAUTH_TOKEN', SECRET)
    session = _session(_Recorded())
    finished = _finished(CLAUDE)()
    monkeypatch.setattr(
        cli_runtime, '_poll', lambda *args: {**finished, 'relay': polled(full=True)}
    )
    agent = ClaudeCodeAgent(model='claude-opus-5-5', host_relay=True)
    result = agent.run(session, session.start(), task='task', budget=Budget())
    assert result.termination_reason == 'completed', result.error
    assert session.trajectory.final_observation.metadata['relay_full'] is True


class _ReadFails(_Recorded):
    """A sandbox whose read of a claimed request fails with *failure*: an exit code (a sandbox
    out of memory, say) or an exception the provider's client raises."""

    def __init__(self, failure: ExecResult | Exception) -> None:
        super().__init__()
        self.failure = failure
        self.read = threading.Event()

    def exec(self, command: str, **options: object) -> ExecResult:
        if _READ in command:
            self.read.set()
            if isinstance(self.failure, Exception):
                raise self.failure
            return self.failure
        return super().exec(command, **options)


@pytest.mark.parametrize(
    ('failure', 'verdict'),
    [(ExecResult(1, 'MemoryError'), True), (SandboxUnreachableError('outage'), False)],
    ids=['in-the-sandbox', 'provider-outage'],
)
def test_a_relay_that_fails_in_the_sandbox_ends_the_run(
    monkeypatch, bare_host, failure, verdict
) -> None:
    # The agent's own processes can make the sandbox fail the relay, so that is scored, as in
    # key mode; only the provider failing is no verdict. Either way the run ends, never hangs.
    monkeypatch.setenv('CLAUDE_CODE_OAUTH_TOKEN', SECRET)
    monkeypatch.setattr(cli_relay_retry, 'RETRY_S', 0)  # the provider fails it throughout
    sandbox = _ReadFails(failure)
    session = _session(sandbox)
    running = {'data': '', 'status': None, 'alive': True, 'started': True}
    polls = count()

    def poll(*args: object) -> dict:
        number = next(polls)
        if number == 0:
            return {**running, 'relay': polled(claimed=[['0', 40]])}
        if number == 1:
            assert sandbox.read.wait(30)
            time.sleep(0.2)  # the forward notes its failure
            return {**running, 'relay': polled()}
        return {**running, 'alive': False}  # the cleanup's polls: the supervisor is gone

    monkeypatch.setattr(cli_runtime, '_poll', poll)
    agent = ClaudeCodeAgent(model='claude-opus-5-5', host_relay=True)
    result = agent.run(session, session.start(), task='task', budget=Budget())
    assert result.termination_reason != 'completed'
    assert session.score().has_verdict is verdict


def test_the_cli_output_of_the_poll_that_ends_the_run_reaches_the_trace(
    monkeypatch, bare_host
) -> None:
    # The CLI printed its first event, and the sandbox could not hold a model call, in one poll.
    monkeypatch.setenv('CLAUDE_CODE_OAUTH_TOKEN', SECRET)
    first = (FIXTURES / CLAUDE).read_bytes().splitlines(keepends=True)[0]
    running = {'status': None, 'alive': True, 'started': True}
    ending = {**running, 'data': base64.b64encode(first).decode(), 'relay': polled(failed=['0'])}
    polls = iter([ending])
    gone = {**running, 'data': '', 'alive': False}  # the cleanup's polls
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: next(polls, gone))
    session = _session(_Recorded())
    agent = ClaudeCodeAgent(model='claude-opus-5-5', host_relay=True)
    result = agent.run(session, session.start(), task='task', budget=Budget())
    assert result.termination_reason != 'completed'
    (_, action) = session.trajectory.steps[-1]
    assert action.events  # the event printed in the poll that ended the run


_FIRST_CALL = {
    # Before any model call went out, on the policy's first action: nothing it did can be why.
    'first-call-first-action': (False, False, False),
    # Once the policy has acted, or a model call went out, its own processes may be why.
    'after-a-step': (True, False, True),
    'after-a-model-call': (False, True, True),
}


@pytest.mark.parametrize(('acted', 'called', 'verdict'), _FIRST_CALL.values(), ids=_FIRST_CALL)
def test_a_model_call_the_sandbox_cannot_hold_is_no_verdict_only_before_any_went_out(
    monkeypatch, bare_host, acted, called, verdict
) -> None:
    monkeypatch.setenv('ANTHROPIC_BASE_URL', unreachable_url())  # a call that went out gets 502
    monkeypatch.setenv('CLAUDE_CODE_OAUTH_TOKEN', SECRET)
    sandbox = _Recorded()
    head = {'method': 'POST', 'target': '/v1/messages', 'headers': [['Host', '127.0.0.1']]}
    request = base64.b64encode(json.dumps(head).encode() + b'\n{}').decode()
    sandbox.answers.insert(0, ('.taken', request))  # what the forward reads back
    session = _session(sandbox)
    observation = session.start()
    if acted:
        session.step(Action(action_type='bash', content='true'))
    running = {'data': '', 'status': None, 'alive': True, 'started': True}
    went_out = [{**running, 'relay': polled(claimed=[['0', 40]])}] if called else []
    failed = {**running, 'relay': polled(failed=['1' if called else '0'])}
    polls = iter([*went_out, failed])
    gone = {**running, 'alive': False}  # the cleanup's polls
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: next(polls, gone))
    agent = ClaudeCodeAgent(model='claude-opus-5-5', host_relay=True)
    result = agent.run(session, observation, task='task', budget=Budget())
    assert result.termination_reason != 'completed'
    assert session.score().has_verdict is verdict
