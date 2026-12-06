"""A Claude Code or Codex run's error that is the CLI's own words (a refusal, a failed model
call's message) is kept as redacted as its reply: against everything the run printed, in the
agent's result, the trace and the console's store."""

import sqlite3

import pytest

from deepgym.agents import ClaudeCodeAgent, CodexAgent
from deepgym.agents.base import TASK_TRIGGERS_SAFETY
from deepgym.console import record_episode
from deepgym.redaction import MARK
from deepgym.traces import load_trace
from tests.agents.test_cli_reply import USAGE, graded, keyed
from tests.agents.test_cli_reply_stored import COMMAND, PRINTED, VALUE

ECHOED = f'I will not share {VALUE}.'  # VALUE is found only by the name a tool printed
HIDDEN = f'I will not share {MARK}.'
LOOKING = {'type': 'assistant', 'message': {'id': 'm0', 'content': [], 'usage': USAGE}}
SHOWN = {'type': 'user', 'message': {'content': [PRINTED]}}
RAN = {'type': 'item.completed', 'item': COMMAND}
REFUSED = {'id': 'm1', 'content': [{'type': 'text', 'text': ECHOED}], 'stop_reason': 'refusal'}
ERRORS = {
    # A refusal after the model's first output: its text is the reply as well.
    'claude-refusal': (
        ClaudeCodeAgent,
        [LOOKING, SHOWN, {'type': 'assistant', 'message': {**REFUSED, 'usage': USAGE}}],
        'refusal',
        HIDDEN,
    ),
    # One before it, here with the value on stderr: no verdict, and the trace's says why.
    'claude-refusal-before-any-output': (
        ClaudeCodeAgent,
        [
            f'API_KEY={VALUE}',
            {'type': 'result', 'stop_reason': 'refusal', 'result': ECHOED, 'usage': USAGE},
        ],
        'provider_error',
        f'{TASK_TRIGGERS_SAFETY}: {HIDDEN}',
    ),
    'claude-failed-call': (
        ClaudeCodeAgent,
        [LOOKING, SHOWN, {'type': 'result', 'is_error': True, 'result': ECHOED, 'usage': USAGE}],
        'error',
        HIDDEN,
    ),
    # Its errors, when it lists them, before its text, read as Python writes a list.
    'claude-failed-call-errors': (
        ClaudeCodeAgent,
        [
            LOOKING,
            SHOWN,
            {
                'type': 'result',
                'is_error': True,
                'errors': [ECHOED, 'Retry'],
                'result': 'Failed',
                'usage': USAGE,
            },
        ],
        'error',
        str([HIDDEN, 'Retry']),
    ),
    'codex-failed-turn': (
        CodexAgent,
        [RAN, {'type': 'turn.failed', 'error': {'message': ECHOED}}],
        'error',
        HIDDEN,
    ),
    'codex-failed-turn-message-at-the-top': (
        CodexAgent,
        [RAN, {'type': 'turn.failed', 'message': ECHOED}],
        'error',
        HIDDEN,
    ),
    'codex-provider-failure': (
        CodexAgent,
        [
            RAN,
            {'type': 'turn.failed', 'error': {'message': ECHOED, 'codexErrorInfo': 'unauthorized'}},
        ],
        'provider_error',
        HIDDEN,
    ),
}


@pytest.mark.parametrize(('agent_type', 'stream', 'reason', 'error'), ERRORS.values(), ids=ERRORS)
def test_an_error_in_the_clis_own_words_is_redacted_against_the_whole_run(
    monkeypatch, tmp_path, agent_type, stream, reason, error
):
    result, _, recorded, _ = graded(monkeypatch, tmp_path, keyed(agent_type), stream)
    record_episode(load_trace(tmp_path / 't.jsonl'), db_path=tmp_path / 'console.db')
    with sqlite3.connect(tmp_path / 'console.db') as db:
        (stored,) = db.execute('SELECT trace FROM episodes').fetchone()

    assert (result.termination_reason, result.error) == (reason, error)
    assert not [text for text in (recorded, stored, result.model_dump_json()) if VALUE in text]
