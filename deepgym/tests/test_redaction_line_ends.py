"""A line can end in `\\r\\n`, in a file from Windows and in what a terminal prints, or in `\\r`
alone, in a progress bar. A credential is hidden there as on a line that ends in `\\n`, and it is
hidden beside a colour code too. The rest of the text stays as it is. The keys here are made up."""

import base64
import json

import pytest

from deepgym.named_values import COLOUR
from deepgym.redaction import MARK, redact_text

KEY = 'xK9mQ2vLp7RtZ8wqB4nT'
TOKEN = f'ghp_{KEY}{KEY[::-1]}'
FORMS = {
    '.env': f'DB_HOST=db\nDB_PASSWORD={KEY}\nDB_PORT=5432\n',
    '.env, quoted': f'DB_PASSWORD="{KEY}"\nDB_HOST="db"\n',
    'export': f'export DB_PASSWORD={KEY}\nexport DB_HOST=db\n',
    'the output of env': f'HOME=/root\nDB_PASSWORD={KEY}\nSHLVL=1\n',
    'the output of cat -n': f'     1\tDB_HOST=db\n     2\tDB_PASSWORD={KEY}\n',
    'YAML': f'db:\n  host: db\n  password: {KEY}\n',
    'TOML': f'[db]\nhost = "db"\npassword = "{KEY}"\n',
    'INI': f'[client]\nuser = app\npassword = {KEY}\n',
    'JSON': f'{{\n  "password": "{KEY}",\n  "port": 5432\n}}\n',
    'JSON, the last one': f'{{\n  "port": 5432,\n  "password": "{KEY}"\n}}\n',
    'nothing to hide': 'name: deepgym\nversion = "0.8.16"\ntotal += run.score\nport: 5432\n',
}


@pytest.mark.parametrize('end', ['\n', '\r\n', '\r'], ids=['LF', 'CRLF', 'CR'])
@pytest.mark.parametrize('form', FORMS)
def test_a_credential_is_hidden_whatever_ends_its_line(form: str, end: str) -> None:
    text = FORMS[form].replace('\n', end)
    assert redact_text(text, ()) == text.replace(KEY, MARK)


@pytest.mark.parametrize(
    'text',
    [
        f'Loading  10%\rLoading 100%\rDB_PASSWORD={KEY}\rDone\n',
        json.dumps({'output': f'DB_HOST=db\r\nDB_PASSWORD={KEY}\r\nDB_PORT=5432'}),
        f'DB_PASSWORD={KEY}\r',
    ],
    ids=['a progress bar writes over its line', 'a string of JSON', 'the last line'],
)
def test_a_credential_is_hidden_where_only_a_carriage_return_shows_its_line(text: str) -> None:
    assert redact_text(text, ()) == text.replace(KEY, MARK)


@pytest.mark.parametrize(
    'text',
    [
        f'\x1b[32m{TOKEN}\x1b[0m',
        f'Logged in with \x1b[1;32m{TOKEN}\x1b[0m.',
        f'\x1b[33m> Authorization: Bearer {TOKEN[4:]}\x1b[0m',
        f'Bearer \x1b[33m{TOKEN[4:]}\x1b[0m',
        f'\x1b[36mpostgres://app:{TOKEN[4:]}@db/app\x1b[0m',
        f'\x1b[32m+\x1b[m\x1b[32mhttps://door:{TOKEN[4:]}@example.org\x1b[m',
    ],
)
def test_a_credential_is_hidden_beside_a_colour_code(text: str) -> None:
    clean = redact_text(text, ())
    assert TOKEN[4:] not in clean and COLOUR.findall(clean) == COLOUR.findall(text)


def test_a_token_ends_where_its_colour_does() -> None:
    # So it is known as it is, and hidden inside another word too.
    assert redact_text(f'with {TOKEN}\x1b[0mand x{TOKEN}.', ()) == f'with {MARK} x{MARK}.'


@pytest.mark.parametrize(
    'form',
    [
        'DB_PASSWORD={}',
        'run --token {} fast',
        'then open(door, key="{}")',
        'Authorization: Bearer {}',
        'see postgres://app:{}@db/app',
        'with ghp_{}Lp7RtZ8wqB4nTxK9 there',
    ],
)
def test_a_key_is_hidden_with_a_match_marked_in_the_middle_of_it(form: str) -> None:
    marked = f'{KEY[:6]}\x1b[01;31m\x1b[K{KEY[6:11]}\x1b[m\x1b[K{KEY[11:]}'  # by grep --color
    clean = form.replace('ghp_{}Lp7RtZ8wqB4nTxK9', '{}').format(MARK)
    text = form.format(marked)
    assert redact_text(text, ()) == clean
    assert json.loads(redact_text(json.dumps({'output': text}), ())) == {'output': clean}


def test_a_private_key_keeps_its_line_ends_so_that_its_base64_is_hidden_too() -> None:
    lines = ('-----BEGIN PRIVATE KEY-----', KEY * 3, KEY[::-1] * 3, '-----END PRIVATE KEY-----')
    key = '\r\n'.join(lines)
    encoded = base64.b64encode(key.encode()).decode()
    shown = redact_text(f'{key}\r\n{encoded}\r\n', ())
    assert KEY not in shown and encoded[:-4] not in shown  # its end holds more than the key
