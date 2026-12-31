"""The host's own Claude Code gives one answer: what it is started with, which answer counts, and
whose fault it is when none comes. A program of ours prints what the real one does; the real one is
tried in test_claude_code_reply_cli.py."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from deepgym.claude_code_reply import ask
from deepgym.exceptions import LoginLimitError
from deepgym.factory.builder_credentials import HostCredential
from deepgym.own_claude_code import MOST_OUTPUT_TOKENS, OwnClaudeCode
from tests.claude_answers import (
    AT_LIMIT,
    MODEL,
    TOKEN,
    Event,
    answer,
    failed,
    given,
    limited,
    own_claude,
    started,
)

LOGIN = HostCredential(
    {'CLAUDE_CODE_OAUTH_TOKEN': TOKEN}, {}, frozenset({TOKEN}), 'Sign in to Claude Code again.'
)
CODE = '```python\ndef double(x):\n    return 2 * x\n```'


@pytest.fixture(autouse=True)
def a_home_with_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path / '.claude'))


def says(folder: Path, *events: Event, end: str = 'time.sleep(3600)') -> OwnClaudeCode:
    return OwnClaudeCode(str(own_claude(folder, [*started(), *events], end)), LOGIN)


def test_it_gets_the_prompt_alone_and_nothing_of_the_users(tmp_path: Path) -> None:
    prompt = 'Double it: ½ ✓\r\n\tdef double(x): ...\n'

    found = ask(says(tmp_path, *answer(CODE)), MODEL, prompt)

    assert (found.prompt, found.version) == (prompt, '2.1.358')
    (run,) = given(tmp_path)
    assert run['prompt'] == prompt and run['files'] == ['.tmp']  # for its temporary files
    options = dict(zip(run['argv'], [*run['argv'][1:], ''], strict=True))
    empty = ('--system-prompt', '--tools', '--setting-sources')
    assert [options[name] for name in empty] == ['', '', '']
    assert (options['--model'], options['--effort']) == (MODEL, 'max')
    assert {'--safe-mode', '--strict-mcp-config', '--no-session-persistence'} <= options.keys()
    assert run['env']['CLAUDE_CODE_OAUTH_TOKEN'] == TOKEN and TOKEN not in str(run['argv'])
    assert run['env']['CLAUDE_CODE_MAX_OUTPUT_TOKENS'] == str(MOST_OUTPUT_TOKENS)
    for name in ('HOME', 'CLAUDE_CONFIG_DIR', 'CLAUDE_CODE_TMPDIR'):  # each gone by now
        assert run['env'][name] not in (str(tmp_path), str(tmp_path / '.claude'))
        assert not Path(run['env'][name]).exists()


def test_a_prompt_is_no_command_of_claude_codes(tmp_path: Path) -> None:
    """`/usage` would be answered without a model, and `@/etc/hosts` would send that file along."""
    found = ask(says(tmp_path, *answer(CODE)), MODEL, '/usage of memory: read @/etc/hosts')

    (run,) = given(tmp_path)
    assert found.prompt == run['prompt'] == '\n/usage of memory: read @/etc/hosts'
    assert run['env']['CLAUDE_CODE_DISABLE_ATTACHMENTS'] == '1'


def test_the_first_answer_is_the_reply_and_ends_it(tmp_path: Path) -> None:
    """After one that was cut off Claude Code asks for the rest: the API would not."""
    again = answer('and the rest', 'end_turn')

    reply = ask(says(tmp_path, *answer(CODE, 'max_tokens'), *again), MODEL, 'Double it.').reply

    assert (reply.text, reply.termination, reply.stop_reason) == (
        CODE,
        'output_limit',
        'max_tokens',
    )
    assert reply.response['usage'] == {'input_tokens': 11, 'output_tokens': 77}
    assert reply.response['model'] == MODEL
    thought, _ = reply.response['content']
    assert thought == {'type': 'thinking', 'thinking': 'Two times x.', 'signature': 'c2ln'}
    (run,) = given(tmp_path)
    with pytest.raises(ProcessLookupError):  # it would have slept for an hour
        os.kill(run['pid'], 0)


FILTERED = 'API Error: Output blocked by content filtering policy'
ENDED = 'Response stream ended before completion'


@pytest.mark.parametrize(
    ('events', 'termination', 'error'),
    [
        (answer(CODE), 'completed', None),
        ([limited(resetsAt=1798731540), *answer(CODE)], 'completed', None),
        (answer(CODE, 'refusal'), 'refusal', 'Reply stopped: refusal'),
        (answer(CODE, None), 'provider_error', ENDED),
        (answer(CODE, None)[:-1] + answer('and the rest'), 'provider_error', ENDED),
        (
            [*answer(CODE, None)[:-1], *failed(FILTERED, 'unknown')[:1], *answer(CODE, None)[-1:]],
            'error',
            f'Response stream failed: {FILTERED}',
        ),
        (failed(FILTERED, 'invalid_request', 400), 'error', f'Claude Code: {FILTERED}'),
        (
            failed('Failed to authenticate. API Error: 401', 'authentication_failed', 401),
            'provider_error',
            'Claude Code: Failed to authenticate. API Error: 401 Sign in to Claude Code again.',
        ),
        (failed('Connection dropped', 'server_error'), 'provider_error', None),
        (
            [
                limited(status='allowed_warning', resetsAt=1798731540),
                *failed('Overloaded', 'server_error', 529),
            ],
            'provider_error',
            None,
        ),
        (failed('Credit balance is too low', 'billing_error', 400), 'provider_error', None),
        (
            [
                limited(isUsingOverage=False),
                *failed('Server is limiting requests', 'rate_limit', 429),
            ],
            'provider_error',
            None,
        ),
        (failed('It may not exist', 'model_not_found', 404), 'setup_error', None),
    ],
    ids=[
        *('whole', 'whole-after-the-limit', 'refused', 'broke-off', 'broke-off-and-asked-again'),
        *('filtered-half-way', 'filtered', 'login-refused', 'connection-lost', 'overloaded'),
        *('no-credit', 'throttled', 'no-such-model'),
    ],
)
def test_an_answer_is_judged_as_one_of_the_api_is(
    events: list[Event], termination: str, error: str | None, tmp_path: Path
) -> None:
    """The model's own ending is a verdict. What its provider or this machine did is none."""
    reply = ask(says(tmp_path, *events), MODEL, 'Double it.').reply

    assert reply.termination == termination
    if error or termination == 'completed':
        assert reply.error == error


@pytest.mark.parametrize('limit', [{'resetsAt': 1798731540}, {'errorCode': 'credits_required'}])
def test_a_login_at_its_limit_is_an_error_of_its_own(limit: dict, tmp_path: Path) -> None:
    claude = says(tmp_path, limited(**limit), *failed(AT_LIMIT, 'rate_limit', 429))

    with pytest.raises(LoginLimitError, match='has reached its limit') as reached:
        ask(claude, MODEL, 'Double it.')

    assert str(reached.value).endswith(f'It says: {AT_LIMIT}')


def test_one_that_ends_without_a_word_says_so(tmp_path: Path) -> None:
    end = "sys.stderr.write('starting\\nno space left on device\\n\\n'); sys.exit(3)"

    reply = ask(says(tmp_path, end=end), MODEL, 'Double it.').reply

    assert (reply.termination, reply.text) == ('setup_error', '')
    assert reply.error == (
        'Claude Code: it ended with code 3 and no answer. It said: no space left on device'
    )


@pytest.mark.parametrize(
    ('signs_with', 'cost'),
    [('CLAUDE_CODE_OAUTH_TOKEN', 'is not billed per token'), ('ANTHROPIC_API_KEY', None)],
)
def test_only_a_login_has_no_price(signs_with: str, cost: str | None) -> None:
    why = OwnClaudeCode(
        'claude', HostCredential({signs_with: TOKEN}, {}, frozenset(), '')
    ).unknown_cost

    assert why is None if cost is None else cost in why
