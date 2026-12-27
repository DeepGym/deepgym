"""A name and its value in structured data: a step's metadata, a verifier's metrics, the event of a
CLI. They are two strings there, and are read together, as in JSON that a command prints. All the
credentials here are made up."""

import json

import pytest
from pydantic import JsonValue

from deepgym.json_redaction import redact_json
from deepgym.redaction import MARK, redactor
from deepgym.traces.redacted import redacted_event

KEY = 'q7Rt2Lm9Xc4Vb8Nz5Wd3'


def _clean(value: JsonValue) -> JsonValue:
    (clean,) = redact_json([value], redactor(()))
    return clean


@pytest.mark.parametrize(
    'value',
    [
        {'DB_PASSWORD': KEY},
        {'GIT_PAT': KEY},
        {'env': {'HOST': 'db', 'API_KEY': KEY}, 'n': 1},
        {'temperature': 1.0, 'logprobs': True, 'top_logprobs': 5, 'api_key': KEY},
        [{'deep': [{'client_secret': KEY}]}],
        {'headers': {'Accept': '*/*', 'Cookie': f'theme=dark; session={KEY}'}},
        {'headers': {'Authorization': f'Basic {KEY}'}},
        # As lists of variables are written, with another field between the two or not.
        {'env': [{'name': 'HOST', 'value': 'db'}, {'name': 'API_KEY', 'value': KEY}]},
        {'Name': '/prod/API_KEY', 'Type': 'SecureString', 'Value': KEY},
    ],
)
def test_a_value_is_hidden_by_the_name_it_stands_under(value: JsonValue) -> None:
    written = json.dumps(value)
    assert json.dumps(_clean(value)) == written.replace(KEY, MARK) != written


@pytest.mark.parametrize('around', ['{}\r\n', ' {}', '\n{} \n'])
def test_what_stands_around_it_does_not_matter(around: str) -> None:
    """As a file with a token is read, or a line of settings that is split at its sign."""
    clean = _clean({'token': around.format(KEY), 'API_KEY': around.format(KEY[::-1])})
    assert clean == dict.fromkeys(('token', 'API_KEY'), around.format(MARK))


def test_it_is_hidden_in_every_other_field_too() -> None:
    clean = _clean({'metadata': {'token': KEY}, 'note': f'It says {KEY} again'})
    assert clean == {'metadata': {'token': MARK}, 'note': f'It says {MARK} again'}


def test_a_part_that_is_not_read_tells_nothing() -> None:
    value = {'kept': {'password': KEY}, 'said': KEY}
    read = redact_json([value], redactor(()), texts=lambda path: path[0] != 'kept')
    assert read == [value]


def test_a_word_is_hidden_beside_its_name_only() -> None:
    value = {'password': 'petclinic', 'path': 'samples/petclinic'}
    assert _clean(value) == {'password': MARK, 'path': 'samples/petclinic'}


@pytest.mark.parametrize(
    'value',
    [
        {'session_id': 'aB3dE5fG7hI9jK1l', 'type': 'tool_use', 'id': 'toolu_01D7FLrfh4GYq7yT1ULF'},
        # A field with `key` in its name is about data, and so is the token of a page.
        {'key': 'Control+ArrowRight', 'keys': 'ctrl+shift+p', 'partitionKey': 'orders:8f3a21'},
        {'key': '66b2f0c9e4b0a1a2b3c4d5e6', 'nextPageToken': KEY, 'continuation_token': KEY},
        [{'name': 'sort_key', 'value': 'last_sync_time'}, {'key': 'cache_key', 'value': KEY}],
        {'tokens': ['getElementById', 'v1beta1x'], 'author': 'Orchid Lantern', 'name': 'API_KEY'},
        {'password': 'Mindestens 8 Zeichen', 'token': 'Token akses tidak valid'},
        {'max_tokens': 104857600, 'passed': True, 'secret': None},
        {'passwords': ['orchid7lantern'], 'keyboard': {'layout': 'orchid7lantern'}},
        # The words of a parser, and of a model with their probabilities, as providers give them.
        {'token': 'function_definition', 'token_type': 'bearer'},
        {'token': 'authentication', 'logprob': -0.3, 'top_logprobs': [{'token': ' important'}]},
    ],
)
def test_what_else_stands_in_fields_stays(value: JsonValue) -> None:
    assert _clean(value) == value


def test_a_trace_hides_it_in_metadata_and_metrics_and_keeps_the_action_whole() -> None:
    step = {
        'step': 1,
        'action': {'action_type': 'tool', 'tool': 'crm', 'arguments': {'password': KEY[::-1]}},
        'observation': {'step': 1, 'content': 'ok', 'metadata': {'password': KEY}},
    }
    result = {'score': 1.0, 'passed': True, 'metrics': {'login': {'api_key': KEY}}}
    clean = redacted_event({'step': step, 'result': result}, redactor(()))
    assert clean['step']['observation']['metadata'] == {'password': MARK}
    assert clean['result']['metrics'] == {'login': {'api_key': MARK}}
    assert clean['step']['action'] == step['action']
