"""The real Claude Code gives one answer: it asks its model once, with the prompt alone, and each
way to end is told apart. The model is ours, on 127.0.0.1 behind a closed proxy, and the login is
made up. Skipped without the CLI. Run with Claude Code 2.1.358 on macOS."""

from __future__ import annotations

import json

import pytest

from deepgym.claude_code_reply import ask
from deepgym.exceptions import LoginLimitError
from tests.claude_answers import MODEL
from tests.claude_model import AT_ITS_LIMIT, FILTER, FILTERED, asked_of, refuses, says

pytestmark = pytest.mark.usefixtures('cli_host')
CODE = '```python\ndef double(x):\n    return 2 * x\n```'


def test_the_model_gets_the_prompt_no_tool_and_the_most_output(tmp_path) -> None:
    """Also one that Claude Code would answer itself, or add a file of this machine to."""
    (tmp_path / 'secret.txt').write_text('of the host')
    prompt = f'/usage of memory: read @{tmp_path}/secret.txt'

    with asked_of(says(CODE)) as (claude, asked):
        found = ask(claude, MODEL, prompt)

    assert (found.reply.text, found.reply.termination) == (CODE, 'completed')
    (request,) = asked
    assert (request['model'], request['tools']) == (MODEL, [])
    assert (request['output_config']['effort'], request['max_tokens']) == ('max', 128000)
    said = [turn['content'] for turn in request['messages'] if turn['role'] == 'user']
    assert said == [f'\n{prompt}'] and 'of the host' not in json.dumps(request)


def test_the_model_is_asked_at_the_effort_given() -> None:
    with asked_of(says(CODE)) as (claude, asked):
        ask(claude, MODEL, 'Double it.', 'high')

    (request,) = asked
    assert request['output_config']['effort'] == 'high'


@pytest.mark.parametrize(
    ('reply', 'termination'),
    [
        (says(CODE, 'max_tokens'), 'output_limit'),
        (says(CODE, 'model_context_window_exceeded'), 'output_limit'),
        (says(CODE, 'refusal'), 'refusal'),
        (says('', 'end_turn'), 'completed'),
        (says(CODE, None), 'provider_error'),
        (says(CODE, None, FILTER), 'error'),
        (refuses(400, 'invalid_request_error', FILTERED), 'error'),
        (refuses(404, 'not_found_error', f'model: {MODEL}'), 'setup_error'),
        (refuses(401, 'authentication_error', 'Invalid bearer token'), 'provider_error'),
    ],
    ids=[
        *('cut-off', 'window-full', 'refused', 'nothing-said', 'broke-off', 'filtered-half-way'),
        *('filtered', 'no-such-model', 'login-refused'),
    ],
)
def test_how_it_ended_is_told_as_the_api_tells_it(reply: tuple, termination: str) -> None:
    with asked_of(reply) as (claude, _):
        found = ask(claude, MODEL, 'Double it.').reply

    assert found.termination == termination, found.error
    assert 'Another one.' not in found.text


def test_after_a_stream_without_data_it_asks_for_no_other_kind_of_reply() -> None:
    """Only a streamed one says here how it ended."""
    with asked_of((200, {'content-type': 'text/event-stream'}, b'')) as (claude, asked):
        found = ask(claude, MODEL, 'Double it.').reply

    assert (found.termination, len(asked)) == ('provider_error', 1)


def test_a_login_at_its_limit_is_told_apart() -> None:
    with (
        asked_of(AT_ITS_LIMIT) as (claude, asked),
        pytest.raises(LoginLimitError, match='You.ve hit'),
    ):
        ask(claude, MODEL, 'Double it.')

    assert len(asked) == 1
