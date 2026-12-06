"""Values a CLI run's end finds only once others are hidden, or only across lines: a token
written right after the run's own key (its prefix starts a word only after `]`), a config value
or an id that looks random only with a mark in it (of the run's key, or of a value found by its
name), also when stderr shows part of them by a name, or over two tools' outputs, and a token
wrapped over two lines of stderr. Each is hidden in every copy the run keeps, also when the
run fails after its reply."""

import json

import pytest

from deepgym.agents import ClaudeCodeAgent, CodexAgent
from deepgym.redaction import MARK
from deepgym.session import SandboxBackend
from deepgym.traces import load_trace
from tests.agents.test_cli_reply import codex, graded, keyed, prints
from tests.agents.test_cli_reply_stored import _replying, _shown_by_a_tool
from tests.test_cli_runtime import request
from tests.test_sandboxes import _USERS, FakeSandbox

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


def test_a_token_wrapped_over_two_lines_of_stderr_is_hidden_in_the_output(monkeypatch):
    token = 'ghp_' + 'A1b2C3d4' * 4 + 'Zz9y'
    prints(monkeypatch, [token[:20], token[20:], *codex('Done.')])

    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    output = backend.run_cli(request(), lambda event: None).output

    assert token[4:20] not in output and token[20:] not in output
