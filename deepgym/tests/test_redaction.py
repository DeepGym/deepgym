"""Redaction of known and secret-looking values. Every key here is fake."""

import base64
import json

import pytest

from deepgym.json_redaction import redact_json, redact_output
from deepgym.redaction import redact_text, redactor

_KEY = 'sk-ant-api03-FAKE0fake1FAKE2fake3FAKE4fake5FAKE6fake7-xyzAA'
_ENCODED = {
    'base64': base64.b64encode(f'user:{_KEY}'.encode()).decode(),
    'base64 url-safe': base64.urlsafe_b64encode(f'xx{_KEY}'.encode()).decode(),
    'base64 wrapped': '\n'.join(
        base64.b64encode(f'{_KEY}'.encode()).decode()[i : i + 20] for i in range(0, 84, 20)
    ),
    'hex': _KEY.encode().hex(),
    'upper hex': _KEY.encode().hex().upper(),
    'percent-encoded': ''.join(f'%{b:02x}' for b in _KEY.encode()),
    'JSON-escaped': json.dumps(_KEY).replace('-', '\\u002d'),
    'split over lines': f'{_KEY[:20]}\n    {_KEY[20:40]}\\\n{_KEY[40:]}',
    'split JSON strings': json.dumps([_KEY[:15], _KEY[15:]]),
    'concatenated': f'"{_KEY[:10]}" + "{_KEY[10:]}"',
}


@pytest.mark.parametrize('text', _ENCODED.values(), ids=_ENCODED)
def test_known_key_is_redacted_in_every_form(text: str) -> None:
    clean = redactor([_KEY], detect=False)([text])[0]
    assert clean != text and '[REDACTED]' in clean
    assert _KEY[12:30] not in clean and _KEY.encode().hex()[24:60] not in clean.lower()


def test_split_key_is_redacted_across_strings_and_json_values() -> None:
    scrub = redactor([_KEY], detect=False)
    assert scrub([f'say {_KEY[:20]}', f'{_KEY[20:]} done']) == ['say [REDACTED]', '[REDACTED] done']
    (event,) = redact_json([{'type': 'text', 'chunks': [_KEY[:7], _KEY[7:]], 'n': 3}], scrub)
    assert event == {'type': 'text', 'chunks': ['[REDACTED]', '[REDACTED]'], 'n': 3}


def test_split_key_is_redacted_across_events_in_the_same_field() -> None:
    events = [
        {'stdout': _KEY[:20]},
        {'stdout': _KEY[20:]},
        {'type': 'delta', 'delta': {'text': f'is {_KEY[:30]}'}},
        {'type': 'other', 'n': 1},
        {'type': 'delta', 'delta': {'text': f'{_KEY[30:]} ok'}},
    ]
    assert redact_json(events, redactor([])) == [
        {'stdout': '[REDACTED]'},
        {'stdout': '[REDACTED]'},
        {'type': 'delta', 'delta': {'text': 'is [REDACTED]'}},
        {'type': 'other', 'n': 1},
        {'type': 'delta', 'delta': {'text': '[REDACTED] ok'}},
    ]


def test_secret_looking_values_from_env_and_credential_files() -> None:
    fakes = {
        'OPENAI_API_KEY': 'not-prefixed-but-named',
        'RANDOM_SETTING': 'Xk29fJ2LqP0aZ8mN4bV7',
        'GH': 'ghp_' + 'A1b2C3d4' * 5,
        'DAYTONA': 'dtn_' + 'ab12' * 16,
        'AWS': 'AKIA' + 'FAKEFAKEFAKEFAKE',
        'SMTP_PASS': 'hunter2hunter2hunter2',
        'DB_PASSWD': 'lowentropylowentropy',
        'SECRET_KEY_BASE': 'abcdef0123456789abcdef0123456789',
    }
    text = '\n'.join(f'{n:6}→{name}={value}' for n, (name, value) in enumerate(fakes.items()))
    text += (
        '\nDATABASE_URL=postgres://app:Pw0rd-not-real@db:5432/x'
        '\n  "client_secret": "abcdEFGH12345678",'
        '\nAuthorization: Bearer abcdefghijklmnop1234'
        '\n-----BEGIN PRIVATE KEY-----\nMIIfake\nfakefake\n-----END PRIVATE KEY-----'
    )
    clean = redact_text(text, [])
    for value in (*fakes.values(), 'Pw0rd-not-real', 'abcdEFGH12345678', 'abcdefghijklmnop1234'):
        assert value not in clean
    assert 'MIIfake' not in clean and 'OPENAI_API_KEY=[REDACTED]' in clean
    # A value found once is hidden wherever it is echoed later, even without its name.
    assert redactor([])([text, 'echo not-prefixed-but-named'])[1] == 'echo [REDACTED]'


@pytest.mark.parametrize(
    'text',
    [
        'COMMIT=3a5f086e950453e56389d8c5f673b007f7900e96',
        'PATH=/usr/local/bin:/usr/bin',
        '  api_key=self.api_key,',
        '  access_token=access_token,',
        'model: claude-opus-4-5-20251101',
        'task-force-0123456789abcdefghij and basic functionality',
        'msg_01XFDUDYJgAACzvnptvVoYEL toolu_01A09q90qw90lq917835lq9',
        '/private/var/folders/xy/T/pytest-of-x/TestBuildCodexTrueGood0Workspace1234/pass',
    ],
)
def test_ordinary_values_stay_readable(text: str) -> None:
    assert redact_text(text, []) == text


def test_raw_output_keeps_json_lines_valid() -> None:
    untouched = json.dumps({'type': 'note', 'text': 'nothing secret'})
    raw = '\n'.join(
        [
            json.dumps({'type': 'user', 'text': f'TOKEN={_KEY}\n', 'parts': [_KEY[:9], _KEY[9:]]}),
            'plain sk-proj-' + 'Zz9' * 10,
            untouched,
            _KEY[:20],
            _KEY[20:],
            '',
        ]
    )
    first, second, third, *split, last = redact_output(raw, redactor([])).split('\n')
    assert json.loads(first) == {
        'type': 'user',
        'text': 'TOKEN=[REDACTED]\n',
        'parts': ['[REDACTED]', '[REDACTED]'],
    }
    assert second == 'plain [REDACTED]'
    assert third == untouched and split == ['[REDACTED]', '[REDACTED]'] and last == ''


@pytest.mark.parametrize('known', [[_KEY], []], ids=['known key', 'detected key'])
def test_duplicate_json_key_cannot_hide_a_key_from_the_stored_bytes(known: list[str]) -> None:
    """json.loads keeps the last duplicate, so the stored line must not come from the parse."""
    line = f'{{"type":"result","text":"{_KEY}","text":"fine"}}'
    nested = f'{{"type":"result","data":{{"text":"{_KEY}","text":"fine"}}}}'
    clean = redact_output(f'{line}\n{nested}\n', redactor(known))
    assert _KEY not in clean and _KEY[12:40] not in clean
    assert clean.count('[REDACTED]') == 2


@pytest.mark.parametrize(
    'found,written',
    [
        ('1000', '1e3'),
        ('1000', '1000.0'),
        ('49217366183', '49217366183.0'),
        ('49217366183', '4.9217366183e10'),
        ('4.9217366183e10', '49217366183'),
        ('49217366183.0', '49217366183'),
    ],
)
def test_a_found_number_is_hidden_in_a_json_line_however_either_is_spelled(found, written):
    line = f'{{"type":"result","n":{written},"other":1001,"note":"fine"}}'
    clean = redact_output(f'{line}\nplain\n', redactor([found]))
    first, rest = clean.split('\n', 1)
    assert json.loads(first) == {'type': 'result', 'n': '[REDACTED]', 'other': 1001, 'note': 'fine'}
    assert rest == 'plain\n'


def test_a_planted_small_number_does_not_blank_every_equal_number():
    """`TOKEN=0.00000000` is found by its name, but a found number under 8 digits is only
    hidden as written: the model cannot blank every 0 a step verifier reads in its output."""
    result = '{"type":"result","is_error":false,"errors":0,"cost":0.0}'
    clean = redact_output(f'TOKEN=0.00000000\n{result}\n', redactor([]))
    assert clean == f'TOKEN=[REDACTED]\n{result}\n'


@pytest.mark.parametrize(
    'found',
    ['49217366184', '3.00000000', '1e3'],  # another value; values of fewer than 8 digits
)
def test_a_number_that_holds_no_found_value_keeps_its_line_whole(found):
    line = '{"type":"result","n":4.9217366183e10,"m":1000,"k":3}'
    assert redact_output(line, redactor([found])) == line


def test_a_known_number_split_by_a_comma_is_redacted():
    assert redactor(['12345678'], detect=False)(['code 1234,5678 ok']) == ['code [REDACTED] ok']


def test_a_known_key_split_over_a_string_a_number_and_a_string_is_redacted():
    scrub = redactor(['sk-ab1234cdef'], detect=False)
    parts = ['[REDACTED]'] * 3
    (clean,) = redact_json([{'parts': ['sk-ab', 1234, 'cdef']}], scrub, numbers=lambda _: True)
    assert clean == {'parts': parts}
    line = redact_output('{"parts":["sk-ab",1234,"cdef"]}', scrub)
    assert json.loads(line) == {'parts': parts}
