"""Tell a random key from a name, a path or a word by how often its letters and digits change, for
the places where little else tells the two apart."""

from __future__ import annotations

import re

# The words of a name, as code and settings put them together: created_at, HTTPBearer, dot-atom.
# Auth0 is a company.
WORD = re.compile(r'(?i:auth0)(?!\d)|[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+')
# Where a letter and a digit meet.
_TO_DIGITS = re.compile(r'(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])')
# In code a number, and the address of an account. A key that is written so has 64 digits.
_HEX_NUMBER = re.compile(r'0[xX]\w{1,63}$')
# An AWS secret access key has no prefix, but its length and its signs: 40 letters, digits, `/` and
# `+`. A hash has no capitals or no small letters, and a long name or a path is under 12 words, as
# one random key in 8,000 is.
_AWS_SECRET = re.compile(
    r'(?<![_.%-])(?=[a-z0-9/+]*[A-Z])(?=[A-Z0-9/+]*[a-z])[A-Za-z0-9/+]{40}(?![=_%-]|\.\w)'
)
# Thirty letters in base64 look so too, and a chess position. With a key stands one of these.
_AWS = re.compile(r'(?i)(?<![a-z])(?:aws|amazon|boto|s3(?![a-z0-9]))|A[KS]IA[0-9A-Z]{16}')
# To see at once where 40 of the signs stand in a row, each is made an `x` and any other a blank.
_RUNS = bytes(b'x '[re.match('[A-Za-z0-9/+]', chr(code)) is None] for code in range(256))


def random_key(value: str) -> bool:
    """Whether letters and digits change in *value* as they do in no name: five times between a
    letter and a digit, or five times between digits, capitals and small letters, with less than
    three of a kind in a row on average. The type `X25519PublicKey` has three changes."""
    if _HEX_NUMBER.match(value):
        return False
    words = WORD.findall(value)
    changes = len(words) - len(re.findall('[A-Za-z0-9]+', value))
    to_digits = len(_TO_DIGITS.findall(value))
    return to_digits > 4 or to_digits > 0 and changes > 4 and sum(map(len, words)) < 3 * len(words)


def aws_secrets(text: str) -> set[str]:
    """What looks like an AWS secret access key in *text*, if that says anywhere that it is about
    AWS."""
    runs = text.encode('ascii', 'replace').translate(_RUNS) + b' '
    keys: set[str] = set()
    end = 0
    while (start := runs.find(b'x' * 40, end)) >= 0:
        end = runs.find(b' ', start)
        key = _AWS_SECRET.match(text, start) if end - start == 40 else None
        if key and len(WORD.findall(key.group())) > 11:
            keys.add(key.group())
    return keys if keys and _AWS.search(text) else set()
