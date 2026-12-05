"""Hide credentials in stored CLI output, including encoded, split and secret-looking values.

Known secrets (a provider key, URL credentials) are matched in their raw, hex and base64
forms on a normalized stream: percent and JSON escapes are decoded, and whitespace,
quotes, commas, ``+`` and backslashes are dropped, across all the strings of one record in
order and across each JSON field's values in consecutive events. A key wrapped over lines,
split into adjacent JSON strings or printed over two stdout lines still matches.
Values that look like credentials are found as well: known token prefixes, URL passwords,
Bearer and Authorization header tokens, private keys, and ``.env`` or config-file
assignments whose name says secret or whose value is high-entropy. Each found value is
then redacted everywhere.
"""

from __future__ import annotations

import base64
import math
import re
from bisect import bisect_right
from collections import Counter
from collections.abc import Collection, Iterable, Iterator, Sequence
from typing import Protocol

MARK = '[REDACTED]'
# Shorter values also occur in ordinary text, so they are replaced only as written.
_MIN_STREAM = 8
_URL_SAFE = str.maketrans('+/', '-_')
# A base64 run shorter than one 4-character group also turns up in unrelated text.
_MIN_BASE64 = 4
_DROPPED = frozenset('"\'`,+\\')
_UNIT = re.compile(
    r'(?P<run>[^\s"\'`,+\\%]+)|\\u(?P<u>[0-9a-fA-F]{4})|%(?P<pct>[0-9a-fA-F]{2})'
    r'|\\(?P<esc>[nrtbf"\'\\/])|.',
    re.S,
)
_ESCAPE = re.compile(r'\\u([0-9a-fA-F]{4})|\\([nrt"\\/])')
_ESCAPED = {'n': '\n', 'r': '\r', 't': '\t'}
_TOKEN = re.compile(
    r'(?<![A-Za-z0-9])(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}'
    r'|github_pat_\w{30,}|glpat-[\w-]{20,}|(?:AKIA|ASIA)[0-9A-Z]{16}|AIza[\w-]{35}'
    r'|(?:e2b|dtn|hf|npm)_[A-Za-z0-9]{20,}|xox[abeoprs]-[A-Za-z0-9-]{10,}'
    r'|[rs]k_live_[A-Za-z0-9]{20,}|eyJ[\w-]{10,}\.eyJ[\w-]{10,}\.[\w-]{10,})'
    r'|-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----',
    re.S,
)
# A URL password, or a token after Bearer or an Authorization header's scheme.
_CARRIED = re.compile(
    r'(?<![A-Za-z0-9+.-])[A-Za-z][A-Za-z0-9+.-]*://[^\s/:@]+:([^\s/@]+)@'
    r'|(?i:\bbearer|authorization["\']?\s*[:=]\s*["\']?\w+)\s+([\w.~+/-]+=*)'
)
# A whole `NAME=value` or `"name": "value"` line, after an optional `cat -n` or Read number.
_ASSIGNMENT = re.compile(
    r'^[ \t]*(?:\d+[\t:\u2192][ \t]*)?(?:export[ \t]+)?["\']?([A-Za-z_][\w.-]*)["\']?'
    r'[ \t]*[:=][ \t]*["\']?([^\s"\'`]+?)["\']?[ \t]*,?[ \t]*$',
    re.M,
)
# A name ending in, or with a part that is, KEY, TOKEN, SECRET, PASS, PASSWD, PWD and so on.
_SECRET_NAME = re.compile(
    r'(?i)(?:keys?|tokens?|secrets?|pass(?:w(?:or)?d|phrase)?|pwd|credentials?|auth)(?:$|[_.-])'
)
_REFERENCE = re.compile(r'[$<{%]|[A-Za-z_]\w*(?:\.\w+)+$')
# A number as JSON writes it. A found value that is one, of eight or more digits before any
# point, hides every such text of its value however either is spelled (4.9217366183e10 and
# 49217366183 alike). Smaller values also occur in ordinary text, as short ones do.
_NUMBER = re.compile(r'-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?')


def base64_forms(needle: str) -> set[str]:
    """The base64 characters *needle*'s bytes alone determine, at each of the three byte
    alignments it can have inside a longer encoding, in the standard and URL-safe alphabets.
    Matched as they are: base64 is case-sensitive."""
    raw = needle.encode('utf-8')
    forms = set()
    for shift in range(3):
        encoded = base64.b64encode(bytes(shift) + raw).decode('ascii')
        inner = encoded[(8 * shift + 5) // 6 : 8 * (shift + len(raw)) // 6]
        forms |= {inner, inner.translate(_URL_SAFE)}
    return {form for form in forms if len(form) >= _MIN_BASE64}


def _units(text: str) -> Iterator[tuple[str, int, int]]:
    """Yield normalized text with its source span; a run of plain characters at once."""
    for unit in _UNIT.finditer(text):
        if unit['run']:
            yield unit['run'], unit.start(), unit.end()
            continue
        code = unit['u'] or unit['pct']
        char = chr(int(code, 16)) if code else '/' if unit['esc'] == '/' else unit.group()
        if not unit['esc'] or char == '/':
            if not char.isspace() and char not in _DROPPED:
                yield char, unit.start(), unit.end()


def _normalized(text: str) -> str:
    return ''.join(piece for piece, _, _ in _units(text))


def _high_entropy(value: str) -> bool:
    """A random-looking token: long, mixed case and digits, and not a path or URL."""
    if len(value) < 16 or ':' in value or value.startswith(('/', '~', '.')):
        return False
    if not (re.search('[a-z]', value) and re.search('[A-Z]', value) and re.search('[0-9]', value)):
        return False
    counts = Counter(value).values()
    return -sum(n / len(value) * math.log2(n / len(value)) for n in counts) >= 3.5


def secret_values(texts: Iterable[str]) -> set[str]:
    """Return credential-looking values found in *texts* (JSON escapes are decoded first)."""
    found = set()
    for text in texts:
        text = _ESCAPE.sub(lambda m: chr(int(m[1], 16)) if m[1] else _ESCAPED.get(m[2], m[2]), text)
        found |= {match.group() for match in _TOKEN.finditer(text)}
        found |= {value for match in _CARRIED.finditer(text) for value in match.groups() if value}
        for name, value in _ASSIGNMENT.findall(text):
            if _REFERENCE.match(value) or value.lower() == name.lower():
                continue
            if _SECRET_NAME.search(name) or _high_entropy(value):
                found.add(value)
    return {value for value in found if len(value) >= _MIN_STREAM}


def _forms(secret: str) -> set[str]:
    hexed = secret.encode().hex()
    return {secret, hexed, hexed.upper(), *base64_forms(secret)}


def _match(
    pattern: re.Pattern[str],
    order: Sequence[int],
    units: list[list[tuple[str, int, int]]],
    texts: Sequence[str],
    spans: list[list[tuple[int, int]]],
) -> None:
    """Add the span of every match in the texts listed in *order*, read as one stream."""
    # One entry per normalized piece, not per character, keeps large traces small.
    stream: list[str] = []
    offsets: list[int] = []
    owners: list[tuple[int, int, int]] = []
    for position, index in enumerate(order):
        for piece, start, end in units[index]:
            offsets.append(offsets[-1] + len(stream[-1]) if stream else 0)
            stream.append(piece)
            owners.append((position, start, end))

    def source(at: int) -> tuple[int, int, int]:
        """The position in *order* and the span that normalized character *at* came from."""
        unit = bisect_right(offsets, at) - 1
        position, start, end = owners[unit]
        if end - start != len(stream[unit]):
            return position, start, end  # One decoded escape.
        start += at - offsets[unit]
        return position, start, start + 1

    for match in pattern.finditer(''.join(stream)):
        (first, start, _), (last, _, end) = source(match.start()), source(match.end() - 1)
        for position in range(first, last + 1):
            index = order[position]
            spans[index].append(
                (start if position == first else 0, end if position == last else len(texts[index]))
            )


def _redact(
    texts: Sequence[str], secrets: Collection[str], groups: Iterable[Sequence[int]]
) -> list[str]:
    forms = {
        normal
        for secret in secrets
        if len(secret) >= _MIN_STREAM
        for form in _forms(secret)
        if len(normal := _normalized(form)) >= _MIN_STREAM
    }
    short = sorted((s for s in secrets if 0 < len(s) < _MIN_STREAM), key=len, reverse=True)
    numbers = {
        value
        for secret in secrets
        if _NUMBER.fullmatch(secret) and abs(value := float(secret)) >= 10 ** (_MIN_STREAM - 1)
    }
    spans: list[list[tuple[int, int]]] = [[] for _ in texts]
    if forms:
        pattern = re.compile('|'.join(map(re.escape, sorted(forms, key=len, reverse=True))))
        units = [list(_units(text)) for text in texts]
        for order in (range(len(texts)), *groups):
            _match(pattern, order, units, texts, spans)
    clean = []
    for text, cuts in zip(texts, spans, strict=True):
        if numbers and _NUMBER.fullmatch(text) and float(text) in numbers:
            clean.append(MARK)
            continue
        merged: list[tuple[int, int]] = []
        for start, end in sorted(cuts):  # The main stream and a field can match the same text.
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        for start, end in reversed(merged):
            text = text[:start] + MARK + text[end:]
        for secret in short:
            text = text.replace(secret, MARK)
        clean.append(text)
    return clean


class Scrub(Protocol):
    """Redact *texts* read as one stream, and each group of their indices as another."""

    def __call__(self, texts: Sequence[str], groups: Iterable[Sequence[int]] = ()) -> list[str]: ...


def redactor(secrets: Collection[str], *, detect: bool = True, carry: bool = False) -> Scrub:
    """Return a function that redacts *secrets*, and with *detect* any secret-looking value,
    across a sequence of strings read as one stream. With *carry*, a value one call finds is
    redacted in every later call too, as *secrets* are, even where it is written bare."""
    known = set(secrets)

    def scrub(texts: Sequence[str], groups: Iterable[Sequence[int]] = ()) -> list[str]:
        groups = list(groups)
        if not detect:
            return _redact(texts, known, groups)
        # A token split over a group's texts is only whole once they are joined.
        joined = (''.join(texts[index] for index in group) for group in groups)
        found = known | secret_values([*texts, *joined])
        if carry:
            known.update(found)
        return _redact(texts, found, groups)

    return scrub


def redact_text(text: str, secrets: Collection[str]) -> str:
    """Hide *secrets* and secret-looking values in one text."""
    return redactor(secrets)([text])[0]
