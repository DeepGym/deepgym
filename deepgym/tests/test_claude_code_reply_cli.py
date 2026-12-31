"""The real Claude Code gives one answer: it asks its model once, with the prompt alone, and each
way to end is told apart. The model is ours, on 127.0.0.1 behind a closed proxy, and the login is
made up. Skipped without the CLI. Run with Claude Code 2.1.358 on macOS."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager

import pytest

from deepgym.claude_code_reply import OwnClaudeCode
from deepgym.exceptions import LoginLimitError
from deepgym.factory.builder_credentials import HostCredential
from deepgym.factory.builder_path import cli_program
from deepgym.factory.stand_in_model import Answering, served
from tests import test_builder
from tests.claude_answers import MODEL, TOKEN, answer
from tests.test_builder_reads_cli import _cli

pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.
_PLATFORM = sys.platform  # bare_host shows it Linux.
CODE = '```python\ndef double(x):\n    return 2 * x\n```'
FILTERED = 'Output blocked by content filtering policy'
RESET = str(int(time.time()) + 3600)
LIMIT = {
    'anthropic-ratelimit-unified-status': 'rejected',
    'anthropic-ratelimit-unified-reset': RESET,
    'anthropic-ratelimit-unified-representative-claim': 'five_hour',
}


def streamed(*events: dict) -> bytes:
    return ''.join(f'event: {e["type"]}\ndata: {json.dumps(e)}\n\n' for e in events).encode()


def says(text: str, stop: str | None = 'end_turn', *then: dict) -> tuple[int, dict, bytes]:
    """The API's answer *text*. Without a *stop* it breaks off, or ends with *then*."""
    events = [event['event'] for event in answer(text, stop)]
    return (
        200,
        {'content-type': 'text/event-stream'},
        streamed(*events[: None if stop else -1], *then),
    )


def refuses(
    status: int, kind: str, said: str, headers: dict | None = None
) -> tuple[int, dict, bytes]:
    body = {'type': 'error', 'error': {'type': kind, 'message': said}}
    return (
        status,
        {'content-type': 'application/json', **(headers or {})},
        json.dumps(body).encode(),
    )


@contextmanager
def asked_of(reply: tuple[int, dict, bytes]) -> Iterator[tuple[OwnClaudeCode, list[dict]]]:
    """The real Claude Code before a model that gives *reply*, and what it is asked. After an
    answer, each further request gets another one, whole: Claude Code asks again after some answers,
    and may still get there before it is ended."""
    asked: list[dict] = []

    class Model(Answering):
        def do_POST(self) -> None:  # noqa: N802
            asked.append(json.loads(self.rfile.read(int(self.headers['content-length']))))
            again = len(asked) > 1 and reply[0] == 200
            status, headers, body = says('Another one.') if again else reply
            self.send_response(status)
            for name, value in ({'connection': 'close'} | headers).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

    with served(Model) as (url, proxies, _):
        env = {'CLAUDE_CODE_OAUTH_TOKEN': TOKEN, 'ANTHROPIC_BASE_URL': url, **proxies}
        login = HostCredential(env, {}, frozenset({TOKEN}), '')
        yield OwnClaudeCode(cli_program('claude', _cli('claude')), login), asked


@pytest.fixture(autouse=True)
def this_system(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('sys.platform', _PLATFORM)


def test_the_model_gets_the_prompt_no_tool_and_the_most_output(tmp_path) -> None:
    """Also one that Claude Code would answer itself, or add a file of this machine to."""
    (tmp_path / 'secret.txt').write_text('of the host')
    prompt = f'/usage of memory: read @{tmp_path}/secret.txt'

    with asked_of(says(CODE)) as (claude, asked):
        found = claude.answer(MODEL, prompt)

    assert (found.reply.text, found.reply.termination) == (CODE, 'completed')
    (request,) = asked
    assert (request['model'], request['tools']) == (MODEL, [])
    assert (request['output_config']['effort'], request['max_tokens']) == ('max', 128000)
    said = [turn['content'] for turn in request['messages'] if turn['role'] == 'user']
    assert said == [f'\n{prompt}'] and 'of the host' not in json.dumps(request)


def test_the_model_is_asked_at_the_effort_given() -> None:
    with asked_of(says(CODE)) as (claude, asked):
        claude.answer(MODEL, 'Double it.', 'high')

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
        (
            says(
                CODE,
                None,
                {
                    'type': 'error',
                    'error': {'type': 'invalid_request_error', 'message': FILTERED},
                },
            ),
            'error',
        ),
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
        found = claude.answer(MODEL, 'Double it.').reply

    assert found.termination == termination, found.error
    assert 'Another one.' not in found.text


def test_a_login_at_its_limit_is_told_apart() -> None:
    reached = refuses(429, 'rate_limit_error', "It would exceed your account's rate limit.", LIMIT)

    with asked_of(reached) as (claude, asked), pytest.raises(LoginLimitError, match='You.ve hit'):
        claude.answer(MODEL, 'Double it.')

    assert len(asked) == 1
