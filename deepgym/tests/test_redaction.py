"""Redaction of known and secret-looking values. Every key here is fake."""

import base64
import itertools
import json
import random

import pytest

from deepgym.json_redaction import redact_json, redact_output
from deepgym.redaction import redact_text, redactor
from tests.linear_time import assert_linear_time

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
        'MODAL': 'as-' + 'ab12' * 5 + 'ab',
        'MODAL_ID': 'ak-' + 'cd34' * 5 + 'cd',
        'AWS': 'AKIA' + 'FAKEFAKEFAKEFAKE',
        'SMTP_PASS': 'hunter2hunter2hunter2',
        'DB_PASS': '1234.56789',
        'API_KEY': '9876.54321',
        'API_KEY_': '4444.33333',
        'AUTH_CODE': '3333.22222',
        'PASS_TOKEN': '5555.44444',
        'PASS_CODE': '87654321',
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
        'It works as-expected, as-intendedbytheauthors and ak-ordinary.',
        'reverted as-3a5f086e950453e56389d8c5f673b007f7900e96',
        'pass_rate: 0.4354838709677419',
        '  "key_accuracy": 0.98765432,',
        'keys.recall = 1.2345e-05',
    ],
)
def test_ordinary_values_stay_readable(text: str) -> None:
    assert redact_text(text, []) == text


@pytest.mark.parametrize('gap', [' ', '\t'])
def test_a_long_gap_in_a_line_takes_no_time(gap: str) -> None:
    short, long = (f'name=x{gap * length}y' for length in (6_250, 100_000))
    assert assert_linear_time(lambda text: redact_text(text, []), short, long) == long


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


_TOKEN = 'ghp_' + 'A1b2C3d4' * 5
_BORDER = 'fixture-own-secret-7f3a9cf'  # its last character is its first
_OVERLAPS = {
    # `is` and the token's first 16 characters, read with the space dropped, start before
    # the token: both are hidden, not the first and the token's last 28 characters.
    'value before a token': (
        [f'is{_TOKEN[:16]}', _TOKEN],
        f'The token is {_TOKEN}.',
        'The token [REDACTED].',
    ),
    'value after a token': (
        [_TOKEN, f'{_TOKEN[-4:]}QRSTUVWX'],
        f'{_TOKEN} QRSTUVWX end',
        '[REDACTED] end',
    ),
    'key written twice over its border': (
        [_BORDER],
        f'ran as {_BORDER}{_BORDER[1:]} end',
        'ran as [REDACTED] end',
    ),
    'short values': (['abcd', 'cdef'], 'see abcdef end', 'see [REDACTED] end'),
    'short value over a long one': (
        [_TOKEN, f'xyz{_TOKEN[:2]}'],
        f'see xyz{_TOKEN} end',
        'see [REDACTED] end',
    ),
    'value that starts another': (
        ['passcode', 'passcode-2024-x'],
        'see passcode-2024-x and passcode-2023 end',
        'see [REDACTED] and [REDACTED]-2023 end',
    ),
    'value that ends another': (
        ['code-2024-x9', 'passcode-2024-x9'],
        'see passcode-2024-x9 and pincode-2024-x9 end',
        'see [REDACTED] and pin[REDACTED] end',
    ),
    'value written over and over': (['abababab'], 'x abababababab y', 'x [REDACTED] y'),
    # Read with the space dropped the two only touch: each is hidden, and the space stays.
    'values a space apart': (
        ['fragment+secret', 'query+secret'],
        'fragment+secret query+secret',
        '[REDACTED] [REDACTED]',
    ),
    'values in other scripts': (
        ['пароль🔑секрет', 'секрет🔑ключ'],
        'см. пароль🔑секрет🔑ключ !',
        'см. [REDACTED] !',
    ),
}


@pytest.mark.parametrize(('known', 'text', 'clean'), _OVERLAPS.values(), ids=_OVERLAPS)
def test_values_that_overlap_are_hidden_whole(known: list[str], text: str, clean: str) -> None:
    assert redactor(known, detect=False)([text]) == [clean]


@pytest.mark.parametrize('alphabet', ['ab', 'aб🔑'])
def test_what_is_hidden_is_every_place_a_value_is(alphabet: str) -> None:
    # Letters only: no encoded form of a value can be in such a text, and nothing is dropped
    # to read it, so every place a value is, overlaps included, is its own span.
    rng = random.Random(139)
    for _ in range(3000):
        lengths = [rng.randint(2, 12) for _ in range(rng.randint(1, 3))]
        known = [''.join(rng.choices(alphabet, k=length)) for length in lengths]
        text = ''.join(rng.choices(alphabet, k=rng.randint(0, 60)))
        hidden = [False] * len(text)
        for value in known:
            for at in range(len(text)):
                if text.startswith(value, at):
                    hidden[at : at + len(value)] = [True] * len(value)
        runs = itertools.groupby(zip(text, hidden), key=lambda pair: pair[1])
        clean = ''.join('[REDACTED]' if run else ''.join(c for c, _ in part) for run, part in runs)
        assert redactor(known, detect=False)([text]) == [clean], (known, text)


def test_a_json_line_that_is_no_object_is_redacted_as_json_and_as_text() -> None:
    line = json.dumps(['API_KEY=Xk9mQ2vLp7RtZ8wq', 12345678, {'note': f'see {_TOKEN}'}])
    first, rest = redact_output(f'{line}\nplain\n', redactor(['12345678'])).split('\n', 1)
    assert json.loads(first) == ['API_KEY=[REDACTED]', '[REDACTED]', {'note': 'see [REDACTED]'}]
    assert rest == 'plain\n'


# Escapes as a line that is no JSON writes them, and the character an event holds for them:
# json.loads joins a pair (in either case), and a CLI event stores half a character as U+FFFD.
_SPELLED = {
    'pair': ('\\ud83d\\ude00', '\N{GRINNING FACE}'),
    'pair-in-capitals': ('\\uD83D\\uDE00', '\N{GRINNING FACE}'),
    'half': ('\\ud800', '\N{REPLACEMENT CHARACTER}'),
}


@pytest.mark.parametrize(('escaped', 'char'), _SPELLED.values(), ids=_SPELLED)
def test_a_value_written_with_escapes_is_hidden_as_its_events_hold_it(escaped, char):
    assert redact_text(f'see ab{escaped}cdefghij', [f'ab{char}cdefghij']) == 'see [REDACTED]'


def test_a_known_number_split_by_a_comma_is_redacted():
    assert redactor(['12345678'], detect=False)(['code 1234,5678 ok']) == ['code [REDACTED] ok']


def test_a_known_key_split_over_a_string_a_number_and_a_string_is_redacted():
    scrub = redactor(['sk-ab1234cdef'], detect=False)
    parts = ['[REDACTED]'] * 3
    (clean,) = redact_json([{'parts': ['sk-ab', 1234, 'cdef']}], scrub, numbers=lambda _: True)
    assert clean == {'parts': parts}
    line = redact_output('{"parts":["sk-ab",1234,"cdef"]}', scrub)
    assert json.loads(line) == {'parts': parts}
