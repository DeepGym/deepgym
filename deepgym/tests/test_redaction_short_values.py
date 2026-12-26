"""A value is hidden however a text spells it: without spaces, quotes, commas, `+` and backslashes.
One of 8 characters can have fewer without those, and so few turn up in ordinary text. It is hidden
as it is written. The passwords here are made up."""

import json

import pytest

from deepgym.json_redaction import redact_run
from deepgym.redaction import MARK, redact_text, redactor

FOUND = ['aB3,x9Kz', 'pa+9,xQ2', 'aB3\\x9Kz', 'x9%2CaB3', '7zK,x3Ba', 'k9,,,,xQ']


@pytest.mark.parametrize('value', FOUND)
def test_a_password_with_signs_is_hidden_where_it_stands_and_later(value: str) -> None:
    text = f'DB_PASSWORD={value}\nlogin app with {value}.'
    assert redact_text(text, ()) == text.replace(value, MARK)


@pytest.mark.parametrize('value', [*FOUND, "it's_9xQ", 'say "9xQ"', 'x9 Q 2 k'])
def test_so_is_one_that_the_caller_knows_but_not_what_is_left_of_it(value: str) -> None:
    left = ''.join(char for char in value if char.isalnum())
    texts = [f'login app with {value}.', f'the word {left} stays']
    assert redactor([value], detect=False)(texts) == [f'login app with {MARK}.', texts[1]]


def test_one_of_a_few_characters_is_too_if_the_caller_names_it() -> None:
    assert redactor(['k9', ',,,'], detect=False)(['door k9 1,,,2']) == [f'door {MARK} 1{MARK}2']


@pytest.mark.parametrize(
    ('text', 'known'),
    [
        ('Password:,,,,,,,,,\nmaple,1,,,,,,,,,end', ()),
        ('Token:,3,,,,,,,\nmaple,3,,,,,,,,', ()),
        ('Password:x,,,,,,,,,\nmax,,,,,,,,,', ()),
        ('password: ++++++++\n src/doors.py | 24 ++++++++++++++++--------', ()),
        ('def knock():\n        return 1', [' ' * 8]),
        ('input_tokens: 1,234,567\nIn all 1,234,567 tokens.', ()),
        ('tokens_per_second: 1,234.56\nThe mean is 1,234.56.', ()),
        ('keys: 0,0,0,0,0\nmaple,0,0,0,0,0', ()),
        ("1'234'567 doors", ["1'234'567"]),
    ],
)
def test_empty_cells_bars_and_counts_stay_readable(text: str, known: list[str]) -> None:
    assert redact_text(text, known) == text


@pytest.mark.parametrize('value', FOUND)
def test_it_is_hidden_in_the_events_and_the_output_of_a_run(value: str) -> None:
    texts = [f'DB_PASSWORD={value}\n', f'login app with {value}.']
    raw = [{'type': 'result', 'content': text} for text in texts]
    events = json.loads(json.dumps(raw))
    output, _ = redact_run(events, raw, {0}, (), '\n'.join(map(json.dumps, raw)))
    assert [event['content'] for event in events] == [text.replace(value, MARK) for text in texts]
    assert [json.loads(line) for line in output.split('\n')] == events
