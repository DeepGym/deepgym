"""Which text of a Claude Code or Codex run the final verifier reads: the model's own answer,
never a later error, a message without text or a block of another type; with a host relay's
credential redacted, also one the host read again mid-run or as the run failed; and the
stored reply when a backend's own ``run_cli`` gives no plain events."""

import pytest

from deepgym import cli_runtime
from deepgym.agents import Budget, ClaudeCodeAgent, CodexAgent
from deepgym.agents.base import play_episode
from deepgym.cli_runtime import CliExecution, CliRequest, EventObserver
from deepgym.redaction import MARK
from tests.agents.test_cli_reply import (
    ANSWER,
    OWN,
    TOKEN,
    USAGE,
    _ReplyGrader,
    claude,
    codex,
    graded,
    keyed,
    packet,
    too_deep_to_keep,
)
from tests.test_traces_agents import make_trace

MESSAGE = claude(ANSWER, subtype='success', result=ANSWER)[0]  # the answer, as text
OTHER_BLOCK = {'type': 'thinking', 'thinking': 'Plan.', 'text': 'Not the answer.'}
CHOICES = {
    # An error result after the answer: the reply stays the message's text.
    'claude-error-result': (
        ClaudeCodeAgent,
        [
            MESSAGE,
            {
                'type': 'result',
                'subtype': 'error_during_execution',
                'is_error': True,
                'result': 'Execution error',
                'usage': USAGE,
            },
        ],
    ),
    # A block of another type gives no reply, whatever fields it carries.
    'claude-other-block': (
        ClaudeCodeAgent,
        [
            {
                **MESSAGE,
                'message': {
                    **MESSAGE['message'],
                    'content': [OTHER_BLOCK, *MESSAGE['message']['content']],
                },
            },
            {'type': 'result', 'subtype': 'error_max_turns', 'usage': USAGE},
        ],
    ),
    # An agent message without text after the answer: the reply stays the answer.
    'codex-message-without-text': (
        CodexAgent,
        [
            codex(ANSWER)[0],
            {'type': 'item.completed', 'item': {'id': 'i2', 'type': 'agent_message', 'text': 7}},
            codex(ANSWER)[1],
        ],
    ),
}


@pytest.mark.parametrize(('agent_type', 'stream'), CHOICES.values(), ids=CHOICES)
def test_only_the_models_answer_is_the_reply(monkeypatch, tmp_path, agent_type, stream):
    result, grade, _, replies = graded(monkeypatch, tmp_path, keyed(agent_type), stream)

    assert replies == [ANSWER] and grade.score == 1.0
    assert result.final_text == ANSWER.replace(TOKEN, MARK)


FRESH = 'fixture-fresh-login-4c1d8e'  # no credential pattern: hidden as the run's own only


class _ReadAgain:
    """Stands in for ``cli_relay.Forwarder``: after the first poll the host has read its
    credential again and got FRESH."""

    def __init__(self, relay, backend, directory, config, *, first_action=False) -> None:
        self._relay, self.polls, self.full = relay, 0, False

    @property
    def secrets(self) -> tuple[str, ...]:
        return (*self._relay.secrets, FRESH) if self.polls else self._relay.secrets

    def part(self) -> str:
        return ''

    def take(self, answer: dict) -> None:
        self.polls += 1

    def close(self) -> None:
        pass


@pytest.mark.parametrize('one_poll', [False, True], ids=['mid-run', 'in-the-last-poll'])
def test_a_relay_credential_read_again_is_hidden_from_the_verifier_and_records(
    monkeypatch, bare_host, tmp_path, one_poll
):
    monkeypatch.setenv('CLAUDE_CODE_OAUTH_TOKEN', OWN)
    monkeypatch.setattr(cli_runtime, 'Forwarder', _ReadAgain)
    said = f'{ANSWER} The relay sent {FRESH}.'
    # Printed before the host read it again, in a line too deep to keep as an event: only the
    # redaction when the run ends, with the credentials as they are then, can hide it there.
    # With one poll the host reads it again after that poll's check, as the run ends.
    reply = too_deep_to_keep(claude(said, subtype='error_max_turns')[0])
    ended = {'type': 'result', 'subtype': 'error_max_turns', 'usage': USAGE}
    done = {'exit_code': 0, 'stop_reason': None}
    polls = [[reply, ended]] if one_poll else [[reply], [ended]]
    packets = iter(packet(events, None if events[-1] is reply else done) for events in polls)
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: next(packets))
    backend = _ReplyGrader()

    with make_trace(tmp_path / 't.jsonl', backend, final_verifier_code='print(1)') as traced:
        agent = ClaudeCodeAgent(model='m', host_relay=True)
        result, grade = play_episode(traced, agent, task='Find the token', budget=Budget())

    assert backend.replies == [f'{ANSWER} The relay sent {MARK}.'] and grade.score == 1.0
    assert FRESH not in traced.path.read_text() and FRESH not in result.model_dump_json()


def test_a_relay_credential_read_again_as_the_run_fails_is_hidden_from_its_records(
    monkeypatch, bare_host, tmp_path
):
    monkeypatch.setenv('CLAUDE_CODE_OAUTH_TOKEN', OWN)
    monkeypatch.setattr(cli_runtime, 'Forwarder', _ReadAgain)
    # The host reads its credential again in the poll that finds the supervisor gone: the
    # run fails in the poll loop, and its records are redacted with the credential read then.
    reply = too_deep_to_keep(claude(f'{ANSWER} The relay sent {FRESH}.')[0])
    died = packet([reply], None, alive=False)
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: died)

    with make_trace(tmp_path / 't.jsonl', _ReplyGrader(), final_verifier_code='print(1)') as traced:
        agent = ClaudeCodeAgent(model='m', host_relay=True)
        result, _ = play_episode(traced, agent, task='Find the token', budget=Budget())

    assert result.error == 'SandboxError' and result.final_text.endswith(f'sent {MARK}.')
    assert FRESH not in traced.path.read_text() and FRESH not in result.model_dump_json()


class _NoPlainEvents(_ReplyGrader):
    """A backend whose own ``run_cli`` hands the CLI's events, *stream*, over without plain
    copies."""

    def __init__(self, stream: list[dict]) -> None:
        super().__init__()
        self.stream = stream

    def run_cli(self, request: CliRequest, on_event: EventObserver) -> CliExecution:
        for event in self.stream:
            on_event(event)
        version = request.supported_version
        return CliExecution(events=tuple(self.stream), output='', exit_code=0, cli_version=version)


# The reply comes from Claude Code's second event here, its result, and from Codex's first.
WITHOUT_PLAIN_EVENTS = {
    'claude': (ClaudeCodeAgent, claude(ANSWER, subtype='success', result=ANSWER)),
    'codex': (CodexAgent, codex(ANSWER)),
}


@pytest.mark.parametrize(
    ('agent_type', 'stream'), WITHOUT_PLAIN_EVENTS.values(), ids=WITHOUT_PLAIN_EVENTS
)
def test_a_run_cli_without_plain_events_gives_the_verifier_the_stored_reply(
    tmp_path, agent_type, stream
):
    backend = _NoPlainEvents(stream)

    with make_trace(tmp_path / 't.jsonl', backend, final_verifier_code='print(1)') as traced:
        result, grade = play_episode(
            traced, keyed(agent_type), task='Find the token', budget=Budget()
        )

    assert backend.replies == [result.final_text] and grade.score == 1.0
