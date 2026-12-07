"""Values a CLI run's end finds only once others are hidden, or only across lines: a token
written right after the run's own key (its prefix starts a word only after `]`), a config value
or an id that looks random only with a mark in it (of the run's key, or of a value found by its
name), also when stderr shows part of them by a name, or over two tools' outputs, a value that
holds a mark in a JSON array line, and a token wrapped over two lines of stderr. Each is
hidden in every copy the run keeps, also when the run fails after its reply, in the trace's
records after the run and in a stored grade, and in a supervisor's error. Stored events keep
their keys."""

import copy
import json

import pytest

from deepgym.agents import Budget, ClaudeCodeAgent, CodexAgent
from deepgym.agents.base import play_episode
from deepgym.cli_runtime import CliExecutionError
from deepgym.console.episode_store import EpisodeStore, record_episode
from deepgym.json_walk import map_json
from deepgym.models import MultiTurnEnvironment
from deepgym.redaction import MARK
from deepgym.session import SandboxBackend, Session, VerifierOutput
from deepgym.traces import export_traces, load_trace, redact_trace
from deepgym.traces.redacted import redact_trajectory
from tests.agents.test_cli_reply import (
    _ReplyGrader,
    codex,
    graded,
    keyed,
    prints,
    too_deep_to_keep,
)
from tests.agents.test_cli_reply_stored import _replying, _shown_by_a_tool
from tests.test_cli_runtime import request
from tests.test_sandboxes import _USERS, FakeSandbox
from tests.test_traces_agents import make_trace

KEY = 'fixture-key-0123'  # the key keyed() gives an agent
GITHUB = 'ghp_' + 'Q7w2E9r4T1y6U3i8O5p0' * 2
HEX = '0123456789abcdef' * 2  # no capital letter: random-looking only with a mark
PASSWORD = 'lowercasepassword123'
# Each: what stderr printed first, the line, the part of it no copy may show, and the line as
# kept. The last three need what each event showed with only its own finds hidden: a value
# stderr shows by its name hides part of the token, the value or the id there too.
FOUND_WHEN_HIDDEN = {
    'token-right-after-the-key': ([], f'{KEY}{GITHUB}', GITHUB, MARK),
    'config-value-random-with-the-mark': ([], f'X=run42-{KEY}', 'run42', f'X={MARK}'),
    'id-random-with-a-found-values-mark': (
        [],
        f'PASSWORD={PASSWORD}\nCACHE_ID={HEX}{PASSWORD}',
        HEX,
        f'PASSWORD={MARK}\nCACHE_ID={MARK}',
    ),
    'token-after-the-key-its-start-found-on-stderr': (
        ['PASSWORD=ghp_ABCD'],
        f'{KEY}ghp_ABCD{GITHUB[4:36]}',
        GITHUB[4:36],
        MARK,
    ),
    'config-value-with-the-key-and-a-value-found-on-stderr': (
        [f'PASSWORD={PASSWORD}'],
        f'X=r4-{KEY}{PASSWORD}',
        'X=r4-',
        f'X={MARK}',
    ),
    'id-whose-back-is-found-on-stderr': (
        [f'TOKEN_X={HEX[:16]}'],
        f'PASSWORD={PASSWORD}\nCACHE_ID=abcdefabcdefabcd{HEX[:16]}{PASSWORD}',
        'abcdefabcdefabcd',
        f'PASSWORD={MARK}\nCACHE_ID={MARK}',
    ),
}


@pytest.mark.parametrize(
    'ending', [{}, {'error': 'The CLI could not be stopped'}], ids=['completed', 'failed']
)
@pytest.mark.parametrize('where', ['reply', 'tool-output'])
@pytest.mark.parametrize('agent_type', [ClaudeCodeAgent, CodexAgent])
@pytest.mark.parametrize(
    ('before', 'line', 'bare', 'shown'), FOUND_WHEN_HIDDEN.values(), ids=FOUND_WHEN_HIDDEN
)
def test_a_value_found_once_the_one_beside_it_is_hidden_is_hidden_in_every_copy(
    monkeypatch, tmp_path, before, line, bare, shown, agent_type, where, ending
):
    said = f'Here:\n{line}\n' if where == 'reply' else 'Done.'
    printed = [] if where == 'reply' else [_shown_by_a_tool(f'{line}\n', agent_type)]
    stream = [*before, *printed, *_replying(said, agent_type)]

    result, _, recorded, _ = graded(monkeypatch, tmp_path, keyed(agent_type), stream, **ending)
    trace = load_trace(tmp_path / 't.jsonl')
    copies = {
        'final_text': result.final_text,
        'trace steps': json.dumps([step.model_dump(mode='json') for step in trace.steps]),
        'trace file': recorded,
        'trajectory': result.trajectory.model_dump_json(),
        'result': result.model_dump_json(),
    }

    assert [name for name, copy in copies.items() if bare in copy] == []
    assert json.dumps(shown)[1:-1] in recorded  # the step's events, hidden as on main
    assert result.final_text == said.replace(line, shown) == trace.final_reply


# Each: what stderr printed first, two tool outputs only read joined show a credential in, and
# the parts no copy may show. The config value looks random with the key's mark; the token
# starts a word after the key's mark, where each output is read as handed over (its start,
# found on stderr, is hidden there too once every value is).
SPLIT = {
    'config-value-then-the-key': ([], ('X=run42-', KEY), ('run42',)),
    'the-key-and-a-token-its-start-found-on-stderr': (
        ['PASSWORD=ghp_ABCD'],
        (f'{KEY}ghp_ABCD{GITHUB[4:12]}', GITHUB[12:36]),
        (GITHUB[4:12], GITHUB[12:36]),
    ),
}


@pytest.mark.parametrize('agent_type', [ClaudeCodeAgent, CodexAgent])
@pytest.mark.parametrize(('before', 'outputs', 'parts'), SPLIT.values(), ids=SPLIT)
def test_a_value_split_over_two_tool_outputs_is_hidden_once_the_key_beside_it_is(
    monkeypatch, tmp_path, before, outputs, parts, agent_type
):
    printed = [_shown_by_a_tool(text, agent_type) for text in outputs]
    stream = [*before, *printed, *_replying('Done.', agent_type)]

    result, _, recorded, _ = graded(monkeypatch, tmp_path, keyed(agent_type), stream)

    assert MARK in recorded  # the events and the output
    copies = (recorded, result.model_dump_json())
    assert not [part for part in parts for copy in copies if part in copy]


@pytest.mark.parametrize('agent_type', [ClaudeCodeAgent, CodexAgent])
def test_a_config_value_only_kept_events_show_is_hidden_where_the_reply_echoes_it(
    monkeypatch, tmp_path, agent_type
):
    # `X=run42-` and the key over two tools' outputs with a line too deep to keep between them:
    # only the kept events, read joined, show the value, and the step output reads that line's
    # text between them. So the reply's echo, with no name, is hidden there by what the events
    # found once the key was hidden.
    deep = too_deep_to_keep(_shown_by_a_tool('zz', agent_type))
    outputs = [_shown_by_a_tool('X=run42-', agent_type), deep, _shown_by_a_tool(KEY, agent_type)]
    stream = [*outputs, *_replying(f'It printed run42-{KEY} there.', agent_type)]

    result, _, recorded, _ = graded(monkeypatch, tmp_path, keyed(agent_type), stream)

    assert 'run42' not in recorded and 'run42' not in result.model_dump_json()
    assert result.final_text == f'It printed {MARK} there.'


@pytest.mark.parametrize('agent_type', [ClaudeCodeAgent, CodexAgent])
def test_a_json_array_line_with_a_value_that_holds_a_mark_hides_it_whole(
    monkeypatch, tmp_path, agent_type
):
    # A line another tool already redacted, printed as a JSON array: no event, so only the
    # step output keeps it, where it is read as JSON, not as one `NAME=value` line.
    line = json.dumps([f'PASSWORD=Zq8vN3pLm2{MARK}'])
    stream = [line, *_replying('Done.', agent_type)]

    result, _, recorded, _ = graded(monkeypatch, tmp_path, keyed(agent_type), stream)

    assert 'Zq8vN3pLm2' not in recorded and 'Zq8vN3pLm2' not in result.model_dump_json()
    assert json.dumps(json.dumps([f'PASSWORD={MARK}']))[1:-1] in recorded


def test_a_token_wrapped_over_two_lines_of_stderr_is_hidden_in_the_output(monkeypatch):
    token = 'ghp_' + 'A1b2C3d4' * 4 + 'Zz9y'
    prints(monkeypatch, [token[:20], token[20:], *codex('Done.')])

    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    output = backend.run_cli(request(), lambda event: None).output

    assert token[4:20] not in output and token[20:] not in output


def _prints_what_the_run_hid(
    self: _ReplyGrader, code: str, timeout: int, env: dict[str, str] | None = None
) -> VerifierOutput:
    """A final verifier that prints the run's key and the token, this over two lines: no
    detection finds either."""
    shown = f'key {KEY}, file: {GITHUB[:24]}\n{GITHUB[24:]}'
    return VerifierOutput(0, json.dumps({'score': 0.0, 'passed': False}), shown)


@pytest.mark.parametrize('agent_type', [ClaudeCodeAgent, CodexAgent])
def test_what_the_run_hid_is_hidden_in_the_trace_where_the_grader_prints_it(
    monkeypatch, tmp_path, agent_type
):
    # Only the step output shows the token, glued to the key on stderr, so only the run's
    # redaction finds it: the trace hides it, and the key, in each record after the run too.
    monkeypatch.setattr(_ReplyGrader, 'verify', _prints_what_the_run_hid)
    prints(
        monkeypatch, [f'curl: (22) auth failed with {KEY}{GITHUB}', *_replying('Done.', agent_type)]
    )
    with make_trace(tmp_path / 't.jsonl', _ReplyGrader(), final_verifier_code='print(1)') as traced:
        play_episode(traced, keyed(agent_type), task='Find it', budget=Budget())
        live = traced.trace

    trace = load_trace(tmp_path / 't.jsonl')
    stored = EpisodeStore(tmp_path / 'c.db').get(record_episode(live, db_path=tmp_path / 'c.db'))
    export_traces([live], 'jsonl', tmp_path / 'out.jsonl')
    copies = {
        'trace file': (tmp_path / 't.jsonl').read_text(),
        'tr.trace': live.model_dump_json(),
        'record_episode(tr.trace)': stored.model_dump_json(),
        'export_traces([tr.trace])': (tmp_path / 'out.jsonl').read_text(),
        'export': redact_trace(trace).model_dump_json(),
    }
    assert [name for name, copy in copies.items() if GITHUB[24:] in copy or KEY in copy] == []
    assert f'key {MARK}, file: {MARK}' in trace.result.stderr == live.result.stderr


@pytest.mark.parametrize('agent_type', [ClaudeCodeAgent, CodexAgent])
def test_what_the_run_hid_is_hidden_in_a_stored_grade_without_a_trace(monkeypatch, agent_type):
    # What record_episode(trajectory, result) stores: the session's trajectory carries what its
    # CLI run hid, and so does a copy of it made in the process, the agent's result's redacted
    # one included, so the grade printed after it is redacted with that too.
    monkeypatch.setattr(_ReplyGrader, 'verify', _prints_what_the_run_hid)
    prints(
        monkeypatch, [f'curl: (22) auth failed with {KEY}{GITHUB}', *_replying('Done.', agent_type)]
    )
    env = MultiTurnEnvironment(
        task='Find it', cli_provider_egress=True, final_verifier_code='print(1)'
    )
    session = Session(env, _ReplyGrader())
    result, grade = play_episode(session, keyed(agent_type), task='Find it', budget=Budget())

    raw = session.trajectory
    given = {
        'trajectory': raw,
        'model_copy()': raw.model_copy(),
        'deepcopy': copy.deepcopy(raw),
        'result.trajectory': result.trajectory,
    }
    stored = {name: redact_trajectory(trajectory, grade) for name, trajectory in given.items()}

    assert GITHUB[24:] in grade.stderr and KEY in raw.hidden
    for trajectory, grade_stored in stored.values():
        assert f'key {MARK}, file: {MARK}' in grade_stored.stderr
        assert trajectory.hidden == raw.hidden
    shown = {name: t.model_dump_json() + g.model_dump_json() for name, (t, g) in stored.items()}
    assert [name for name, text in shown.items() if GITHUB[24:] in text or KEY in text] == []


@pytest.mark.parametrize('agent_type', [ClaudeCodeAgent, CodexAgent])
def test_stored_events_keep_their_keys_when_their_stream_holds_a_mark(
    monkeypatch, tmp_path, agent_type
):
    # The key in a tool's output marks the kept events, and a line too deep to keep makes them
    # a stream of their own, where each event's keys run into its strings: the reply's last
    # words, "Bearer " and the next event's keys, read as a token there. That stream is not
    # read again, so no key is hidden.
    said = 'Send it as Bearer '
    deep = too_deep_to_keep(_shown_by_a_tool('zz', agent_type))
    stream = [_shown_by_a_tool(f'env shows {KEY}', agent_type), deep, *_replying(said, agent_type)]

    result, _, _, _ = graded(monkeypatch, tmp_path, keyed(agent_type), stream)

    (step,) = load_trace(tmp_path / 't.jsonl').steps
    kept = [event for event in stream if event is not deep]
    assert [_shape(event) for event in step.action.events] == [_shape(event) for event in kept]
    assert result.final_text == said


def _shape(event: dict) -> object:
    """*event* with each string blanked: its keys and how they nest."""
    return map_json(event, lambda _text, _path: '')


def test_a_supervisor_error_hides_a_token_glued_to_the_runs_key(monkeypatch):
    prints(monkeypatch, codex('Done.'), error=f'worker failed with {KEY}{GITHUB}')

    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    with pytest.raises(CliExecutionError) as failed:
        backend.run_cli(request(env={'ANTHROPIC_API_KEY': KEY}), lambda event: None)

    assert str(failed.value) == f'CLI supervision failed: worker failed with {MARK}{MARK}'
