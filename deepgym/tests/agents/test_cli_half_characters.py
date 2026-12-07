"""A Claude Code event that holds half a character (a lone surrogate: Claude Code writes the
escape `\\ud83d` when it cuts a string inside an emoji) is redacted and stored as any other,
with U+FFFD in its place, and a line that is no event reads that escape as the event does, as
does a text of the supervisor's status. If the redaction at a run's end still fails, every text
the run's observers hold is hidden: none is stored half redacted."""

import json
import sqlite3

import pytest

from deepgym import cli_runtime
from deepgym.agents import ClaudeCodeAgent, CodexAgent
from deepgym.console import record_episode
from deepgym.json_reading import json_container
from deepgym.json_walk import map_json
from deepgym.redaction import MARK
from deepgym.session import SandboxBackend
from deepgym.traces import load_trace
from tests.agents.test_cli_reply import TOKEN, claude, graded, keyed, prints, too_deep_to_keep
from tests.agents.test_cli_reply_stored import _replying, _shown_by_a_tool
from tests.test_cli_runtime import _Shell, request
from tests.test_sandboxes import _USERS, FakeSandbox


def _printed(text: str) -> dict:
    """A Claude Code event for a tool that printed *text*: JSON writes its half character as
    an escape, as the CLI does."""
    result = {'type': 'tool_result', 'tool_use_id': 't1', 'content': text}
    return {'type': 'user', 'message': {'content': [result]}}


HALVES = {
    # A cut emoji, then a token in the reply.
    'cut-emoji': (
        _printed('emoji cut \ud83d'),
        f'The token is {TOKEN}.',
        TOKEN,
        'emoji cut \N{REPLACEMENT CHARACTER}',
    ),
    # A cut emoji beside a token in one line: the line is written again, from its parse.
    'cut-emoji-beside-a-token': (
        _printed(f'emoji cut \ud83d before {TOKEN}'),
        'Done.',
        TOKEN,
        f'emoji cut \N{REPLACEMENT CHARACTER} before {MARK}',
    ),
    # The second half of a cut emoji, alone.
    'second-half': (
        _printed('\udc00 rest of a cut emoji'),
        'Done.',
        '\udc00',
        '\N{REPLACEMENT CHARACTER} rest of a cut emoji',
    ),
    # Half a character inside a value a tool printed under its name, which the reply gives.
    'in-a-found-value': (
        _printed('API_KEY=abc\ud800defghijklmnop'),
        'The key is abc\ud800defghijklmnop.',
        'defghijklmnop',
        f'API_KEY={MARK}',
    ),
}


@pytest.mark.parametrize(('printed', 'said', 'value', 'kept'), HALVES.values(), ids=HALVES)
def test_a_run_whose_events_hold_half_a_character_is_redacted_and_stored(
    monkeypatch, tmp_path, printed, said, value, kept
):
    stream = [printed, *claude(said, subtype='success', result=said)]

    result, _, recorded, _ = graded(monkeypatch, tmp_path, keyed(ClaudeCodeAgent), stream)
    record_episode(load_trace(tmp_path / 't.jsonl'), db_path=tmp_path / 'console.db')
    with sqlite3.connect(tmp_path / 'console.db') as db:
        (stored,) = db.execute('SELECT trace FROM episodes').fetchone()

    assert result.termination_reason == 'completed' and value not in result.final_text
    assert kept in recorded
    assert not [text for text in (recorded, stored, result.model_dump_json()) if value in text]


def test_a_redaction_that_fails_hides_every_text_the_runs_observers_hold(monkeypatch):
    def fails(*args: object) -> None:
        raise RuntimeError('redaction failed')

    monkeypatch.setattr(cli_runtime, 'redact_run', fails)
    deep = too_deep_to_keep(_printed('API_KEY=Xk9mQ2vLp7RtZ8wq'))  # observed, not kept
    prints(monkeypatch, [_printed('API_KEY=Xk9mQ2vLp7RtZ8wq'), deep, *claude(f'See {TOKEN}.')])
    handed: list[dict] = []  # the dicts a session stores when a run fails

    with pytest.raises(RuntimeError, match='redaction failed'):
        SandboxBackend(FakeSandbox(False, [_USERS])).run_cli(request(), handed.append)

    texts: list[str] = []
    for event in handed:
        map_json(
            event,
            lambda text, _: texts.append(text) or text,
            lambda key, _: texts.append(key) or key,
        )
    assert len(handed) == 4 and set(texts) == {MARK}


def test_an_escape_with_capital_hex_digits_is_made_whole_too():
    assert json_container('["a\\uD83Db"]') == ['a\N{REPLACEMENT CHARACTER}b']


@pytest.mark.parametrize('field', ['error', 'cli_version', 'version_error'])
def test_half_a_character_in_a_status_text_reads_as_u_fffd(tmp_path, field):
    # The real poll, on the status as the supervisor's JSON escapes it: kept, it can't be stored.
    status = f'{{"exit_code": 1, "stop_reason": null, "{field}": "a\\ud800"}}'
    (tmp_path / 'status.json').write_text(status)
    read = cli_runtime._poll(_Shell(), str(tmp_path), 0)['status'][field]
    assert read.encode() == 'a\N{REPLACEMENT CHARACTER}'.encode()


# A value found by its name with half a character in it, or a whole one that JSON writes as
# two halves; a line that is no event holds it as JSON writes it, escapes as plain text.
SPELLED = {'half': 'Zq8vN\ud800mL2xR7tK9wQ4', 'emoji': 'Zq8vN\N{GRINNING FACE}mL2xR7tK9wQ4'}


@pytest.mark.parametrize('found_in', ['plain-line', 'event'])
@pytest.mark.parametrize('agent_type', [ClaudeCodeAgent, CodexAgent])
@pytest.mark.parametrize('value', SPELLED.values(), ids=SPELLED)
def test_a_value_spelled_with_escapes_in_a_line_that_is_no_event_matches_its_event_copies(
    monkeypatch, tmp_path, value, agent_type, found_in
):
    escaped = json.dumps(value)[1:-1]
    if found_in == 'plain-line':  # then given in the reply
        stream = [f'API_KEY={escaped}', *_replying(f'The key is {value}.', agent_type)]
    else:  # then echoed in a plain line, which the step's output keeps
        shown = _shown_by_a_tool(f'API_KEY={value}\n', agent_type)
        stream = [shown, f'echo {escaped}', *_replying('Done.', agent_type)]

    result, _, recorded, _ = graded(monkeypatch, tmp_path, keyed(agent_type), stream)

    assert not [text for text in (recorded, result.model_dump_json()) if value[6:] in text]
