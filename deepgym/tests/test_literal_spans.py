"""The automaton that finds where a text holds any of many values, overlaps included."""

import pytest

from deepgym.literal_spans import LiteralSpans
from deepgym.redaction import redact_text

_TOKEN = 'ghp_' + 'A1b2C3d4E5' * 4


def test_a_value_longer_than_a_byte_can_count_is_found() -> None:
    value = 'k' * 150 + 'Q' * 150  # as a private key, or a long token's hex form
    assert list(LiteralSpans([value]).find(f'x{value}y')) == [(1, 301)]


def test_a_value_that_starts_with_a_character_special_in_a_pattern_is_found() -> None:
    found = LiteralSpans(['^hunter2xyz', 'abcdefgh12'])  # `^` first would negate a class
    assert list(found.find('see abcdefgh12 and ^hunter2xyz')) == [(4, 14), (19, 30)]


def test_half_a_character_is_read_as_itself_in_a_value_and_in_the_text() -> None:
    # A lone surrogate, which json.loads gives for a `\ud83d` escape: Claude Code writes one
    # when it cuts a string inside an emoji.
    found = LiteralSpans(['ab\ud83dcd', 'x\udc00y'])
    assert list(found.find('-ab\ud83dcd-x\udc00y-ab\ud83d-')) == [(1, 6), (7, 10)]


_HALVES = {
    'next to a token': (f'emoji cut \ud83d here, then {_TOKEN}', _TOKEN),
    'in a config value': ('API_KEY=abc\ud800defghijklmnop', 'defghijklmnop'),
    'in a URL password': ('https://user:pa\ud800sswordvalue@host/x', 'sswordvalue'),
    'in a private key': (
        '-----BEGIN RSA PRIVATE KEY-----\nab\ud800cd\n-----END RSA PRIVATE KEY-----',
        'cd\n',
    ),
}


@pytest.mark.parametrize(('text', 'value'), _HALVES.values(), ids=_HALVES)
def test_a_value_beside_or_holding_half_a_character_is_hidden(text: str, value: str) -> None:
    assert value not in redact_text(text, ['known-secret-1234'])
