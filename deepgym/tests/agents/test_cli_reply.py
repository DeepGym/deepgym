"""A Claude Code or Codex run is graded on the reply its CLI wrote. Only the run's own secrets
(the provider key, Claude Code's workspace id, a host relay's credentials) are taken out of
the final verifier's copy; what the run stores (its events, the agent's result, the trace)
keeps the reply redacted."""

import base64
import json
from pathlib import Path

import pytest

from deepgym import cli_runtime
from deepgym.agents import Agent, AgentResult, Budget, ClaudeCodeAgent, CodexAgent
from deepgym.agents.base import play_episode
from deepgym.cli_runtime import EVENT_NESTING
from deepgym.json_walk import nesting
from deepgym.models import Action, MultiTurnEnvironment, Observation, RunResult
from deepgym.redaction import MARK
from deepgym.session import LocalBackend, SandboxBackend, Session, VerifierOutput
from deepgym.traces import load_trace
from tests.agents import test_api as tool
from tests.agents.test_trace_redaction import KEY, REDACTED, SAID, SEES_KEY, _replying
from tests.cli_relay_stand_ins import polled
from tests.test_cli_runtime import request
from tests.test_sandboxes import _USERS, FakeSandbox
from tests.test_traces_agents import make_trace

TOKEN = 'ghp_' + 'A1b2C3d4' * 5  # the task's answer, found by its token prefix alone
ANSWER = f'The deploy token is {TOKEN}.'
USAGE = {'input_tokens': 5, 'output_tokens': 4}
OWN = 'fixture-own-secret-7f3a9c'  # no credential pattern: hidden as the run's own only


def claude(*texts: str, **result: object) -> list[dict]:
    """A Claude Code run: one message with *texts* as its text blocks, then its result."""
    content = [{'type': 'text', 'text': text} for text in texts]
    message = {'id': 'm1', 'content': content, 'usage': USAGE}
    return [{'type': 'assistant', 'message': message}, {'type': 'result', 'usage': USAGE, **result}]


def keyed(agent_type: type) -> ClaudeCodeAgent | CodexAgent:
    """An agent of *agent_type* on a fixture key."""
    return agent_type(model='m', api_key='fixture-key-0123', allow_model_credentials=True)


def codex(text: str) -> list[dict]:
    """A Codex run whose agent message is *text*."""
    message = {'id': 'i1', 'type': 'agent_message', 'text': text}
    return [{'type': 'item.completed', 'item': message}, {'type': 'turn.completed', 'usage': USAGE}]


def too_deep_to_keep(event: dict) -> dict:
    """*event* with lists nested one level deeper than a kept event can go: the agent still
    reads it, and its line stays in the output as text."""
    lists: list = []
    for _ in range(EVENT_NESTING - 1):
        lists = [lists]
    deep = {**event, 'lists': lists}
    assert nesting(deep) == EVENT_NESTING + 1
    return deep


class _ReplyGrader(SandboxBackend):
    """A sandbox whose CLI prints what ``cli_runtime._poll`` hands back, and whose final
    verifier passes when the reply it is handed holds the token."""

    def __init__(self) -> None:
        super().__init__(FakeSandbox(False, [_USERS]))
        self.replies: list[str] = []

    def write_reply(self, content: bytes) -> str:
        self.replies.append(content.decode())
        return 'final_reply.txt'

    def verify(self, code: str, timeout: int, env: dict[str, str] | None = None) -> VerifierOutput:
        passed = TOKEN in self.replies[-1]
        return VerifierOutput(0, json.dumps({'score': float(passed), 'passed': passed}), '')


def packet(stream: list[dict | str], status: dict | None, *, alive: bool = True) -> dict:
    """What a poll reads when the CLI printed *stream*, a JSON line per event and a text as it
    is, one line each: *status* is None while it runs, and *alive* whether its supervisor is."""
    lines = (line if isinstance(line, str) else json.dumps(line) for line in stream)
    data = ''.join(f'{line}\n' for line in lines).encode()
    read = {'data': base64.b64encode(data).decode(), 'status': status, 'relay': polled()}
    return {**read, 'alive': alive, 'started': True}


def prints(monkeypatch: pytest.MonkeyPatch, stream: list[dict | str], **status: object) -> None:
    """Make the sandbox's CLI print *stream* and end with *status* (by default, exit code 0)."""
    ended = packet(stream, {'exit_code': 0, 'stop_reason': None, **status})
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: ended)


def graded(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    agent: Agent,
    stream: list[dict | str],
    **status: object,
) -> tuple[AgentResult, RunResult, str, list[str]]:
    """Play a traced episode of *agent*, whose CLI prints *stream* and ends with *status*.
    Return its result, its grade, what the trace file holds and the replies the final
    verifier was handed."""
    prints(monkeypatch, stream, **status)
    backend = _ReplyGrader()
    with make_trace(tmp_path / 't.jsonl', backend, final_verifier_code='print(1)') as traced:
        result, grade = play_episode(traced, agent, task='Find the token', budget=Budget())
    return result, grade, traced.path.read_text(), backend.replies


SHAPES = {
    # Claude Code's reply is its result's text.
    'claude-result': (ClaudeCodeAgent, claude(ANSWER, subtype='success', result=ANSWER), ANSWER),
    # A run cut short has no result text: its reply is the last message's texts, joined.
    'claude-texts': (
        ClaudeCodeAgent,
        claude('The deploy token is', f'{TOKEN}.', subtype='error_max_turns'),
        f'The deploy token is\n{TOKEN}.',
    ),
    # Codex's reply is its last agent message.
    'codex': (CodexAgent, codex(ANSWER), ANSWER),
    # A line too deep to keep comes first: the reply is still read from its own event.
    'codex-after-a-deep-line': (
        CodexAgent,
        [
            too_deep_to_keep({'type': 'item.completed', 'item': {'id': 'i0', 'type': 'reasoning'}}),
            *codex(ANSWER),
        ],
        ANSWER,
    ),
}


@pytest.mark.parametrize(('agent_type', 'stream', 'reply'), SHAPES.values(), ids=SHAPES)
def test_a_cli_agent_is_graded_on_the_reply_its_cli_wrote(
    monkeypatch, tmp_path, agent_type, stream, reply
):
    agent = agent_type(model='m', api_key='fixture-key-0123', allow_model_credentials=True)

    result, grade, recorded, replies = graded(monkeypatch, tmp_path, agent, stream)

    assert replies == [reply] and grade.score == 1.0  # the verifier read the token
    stored = reply.replace(TOKEN, MARK)
    assert result.final_text == stored and TOKEN not in result.model_dump_json()
    assert TOKEN not in recorded and load_trace(tmp_path / 't.jsonl').final_reply == stored


OWN_SECRETS = {
    'claude-key': (ClaudeCodeAgent, {}, {'api_key': OWN, 'allow_model_credentials': True}),
    'claude-workspace': (
        ClaudeCodeAgent,
        {'ANTHROPIC_WORKSPACE_ID': OWN},
        {'api_key': 'fixture-key-0123', 'allow_model_credentials': True},
    ),
    'claude-relay': (ClaudeCodeAgent, {'CLAUDE_CODE_OAUTH_TOKEN': OWN}, {'host_relay': True}),
    'codex-key': (CodexAgent, {}, {'api_key': OWN, 'allow_model_credentials': True}),
}


@pytest.mark.parametrize(
    ('agent_type', 'environ', 'options'), OWN_SECRETS.values(), ids=OWN_SECRETS
)
def test_the_final_verifier_never_reads_the_runs_own_secrets(
    monkeypatch, bare_host, tmp_path, agent_type, environ, options
):
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    said = f'{ANSWER} It ran as {OWN}.'
    stream = (
        codex(said) if agent_type is CodexAgent else claude(said, subtype='success', result=said)
    )

    result, grade, recorded, replies = graded(
        monkeypatch, tmp_path, agent_type(model='m', **options), stream
    )

    assert replies == [f'{ANSWER} It ran as {MARK}.'] and grade.score == 1.0
    assert OWN not in recorded and OWN not in result.model_dump_json()


@pytest.mark.parametrize('agent_type', [ClaudeCodeAgent, CodexAgent])
def test_a_key_written_twice_over_its_border_is_hidden_whole(monkeypatch, tmp_path, agent_type):
    key = f'{OWN}f'  # its last character is its first: twice over it, the two overlap
    said = f'{ANSWER} It ran as {key}{key[1:]}.'
    stream = (
        codex(said) if agent_type is CodexAgent else claude(said, subtype='success', result=said)
    )
    agent = agent_type(model='m', api_key=key, allow_model_credentials=True)

    result, grade, recorded, replies = graded(monkeypatch, tmp_path, agent, stream)

    assert replies == [f'{ANSWER} It ran as {MARK}.'] and grade.score == 1.0
    assert key[1:] not in recorded and key[1:] not in result.model_dump_json()


def test_plain_events_hide_only_the_runs_own_secrets_and_are_never_shown(monkeypatch):
    texts = [f'key {OWN[:10]}', f'{OWN[10:]} {ANSWER}']  # the key split over two messages
    prints(
        monkeypatch,
        [
            {
                'type': 'assistant',
                'message': {'id': f'm{n}', 'content': [{'type': 'text', 'text': t}]},
            }
            for n, t in enumerate(texts)
        ],
    )
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))

    execution = backend.run_cli(request(env={'ANTHROPIC_API_KEY': OWN}), lambda event: None)

    def said(events):
        return [event['message']['content'][0]['text'] for event in events]

    assert said(execution.plain_events) == [f'key {MARK}', f'{MARK} {ANSWER}']
    assert said(execution.events) == [f'key {MARK}', f'{MARK} {ANSWER.replace(TOKEN, MARK)}']
    shown = (repr(execution), execution.model_dump_json(), str(execution.model_dump()))
    assert not [text for text in shown for value in (TOKEN, OWN[:10], OWN[10:]) if value in text]


def test_the_last_reply_given_replaces_the_recorded_copy_too():
    session = Session(MultiTurnEnvironment(task='Name the customer'), LocalBackend())
    session.start()
    session.reply('plain', recorded='kept')
    assert session.final_reply == 'kept'
    session.reply('later')
    assert session.final_reply == 'later'
    session.reply('plain', recorded='kept')
    session.step(Action(action_type='done', content='Schmidt'))
    assert session.final_reply == 'Schmidt'


class _Rebuilt:
    """An agent that hands back a library agent's result rebuilt from its dump."""

    def __init__(self, agent: Agent) -> None:
        self.agent = agent

    def run(
        self, session: Session, initial: Observation, *, task: str, budget: Budget
    ) -> AgentResult:
        result = self.agent.run(session, initial, task=task, budget=budget)
        return AgentResult.model_validate(result.model_dump())


def test_a_cli_result_rebuilt_from_its_dump_is_still_graded_on_the_real_reply(
    monkeypatch, tmp_path
):
    agent = ClaudeCodeAgent(model='m', api_key='fixture-key-0123', allow_model_credentials=True)
    stream = claude(ANSWER, subtype='success', result=ANSWER)

    result, grade, _, replies = graded(monkeypatch, tmp_path, _Rebuilt(agent), stream)

    assert replies == [ANSWER] and grade.score == 1.0
    assert result.final_text == ANSWER.replace(TOKEN, MARK)


def test_an_api_result_rebuilt_from_its_dump_is_still_graded_on_the_real_reply(
    app, monkeypatch, tmp_path
):
    agent, _ = _replying(monkeypatch, 'anthropic', SAID)
    with tool._traced(app, tmp_path / 't.jsonl', final_verifier_code=SEES_KEY) as tr:
        result, grade = play_episode(tr, _Rebuilt(agent), task='Triage', budget=tool.UNLIMITED)

    assert grade.score == 1.0  # the verifier read the key
    assert result.final_text == REDACTED and KEY not in result.model_dump_json()
