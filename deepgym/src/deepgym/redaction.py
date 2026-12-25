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
import codecs
import math
import re
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from typing import Protocol

from deepgym.literal_spans import LiteralSpans

codecs.lookup('utf-16-le')  # _decoded's, loaded now for the reason literal_spans loads its own

MARK = '[REDACTED]'
# Shorter values also occur in ordinary text, so they are replaced only as written.
MIN_STREAM = 8
# How many automata a redactor keeps for reuse (see _automaton).
_AUTOMATA = 8
_URL_SAFE = str.maketrans('+/', '-_')
# A base64 run shorter than one 4-character group also turns up in unrelated text.
_MIN_BASE64 = 4
_DROPPED = frozenset('"\'`,+\\')
# A \u escape's code: a surrogate pair's two halves (one character), else one code.
_U_HEX = r'[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}|[0-9a-fA-F]{4}'
_UNIT = re.compile(
    rf'(?P<run>[^\s"\'`,+\\%]+)|\\u(?P<u>{_U_HEX})|%(?P<pct>[0-9a-fA-F]{{2}})'
    r'|\\(?P<esc>[nrtbf"\'\\/])|.',
    re.S,
)
_ESCAPE = re.compile(rf'\\u({_U_HEX})|\\([nrt"\\/])')
_ESCAPED = {'n': '\n', 'r': '\r', 't': '\t'}
_TOKEN = re.compile(
    r'(?<![A-Za-z0-9])(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}'
    r'|github_pat_\w{30,}|glpat-[\w-]{20,}|(?:AKIA|ASIA)[0-9A-Z]{16}|AIza[\w-]{35}'
    r'|(?:e2b|dtn|hf|npm)_[A-Za-z0-9]{20,}|a[ks]-[A-Za-z0-9]{22}(?![A-Za-z0-9])'
    r'|xox[abeoprs]-[A-Za-z0-9-]{10,}'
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
    r'[ \t]*[:=][ \t]*["\']?([^\s"\'`]+?)["\']?(?:[ \t]*,)?[ \t]*$',
    re.M,
)
# A name ending in, or with a part that is, KEY, TOKEN, SECRET, PASS, PASSWD, PWD and so on.
_SECRET_NAME = re.compile(
    r'(?i)(?:keys?|tokens?|secrets?|pass(?:w(?:or)?d|phrase)?|pwd|credentials?|auth)(?:$|[_.-])'
)
# A decimal number under a name that goes on after PASS or KEY, such as `pass_rate`, is a measure.
_GOES_ON = re.compile(r'(?i)(?:pass|keys?)[_.-](?=.)')
_DECIMAL = re.compile(r'-?\d+\.\d+(?:[eE][+-]?\d+)?')
_REFERENCE = re.compile(r'[$<{%]|[A-Za-z_]\w*(?:\.\w+)+$')
# A number as JSON writes it. A found value that is one, of eight or more digits before any
# point, hides every such text of its value however either is spelled (4.9217366183e10 and
# 49217366183 alike). Smaller values also occur in ordinary text, as short ones do.
_NUMBER = re.compile(r'-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?')


def base64_forms(needle: str) -> set[str]:
    """The base64 characters *needle*'s bytes alone determine, at each of the three byte
    alignments it can have inside a longer encoding, in the standard and URL-safe alphabets.
    Matched as they are: base64 is case-sensitive. A lone surrogate (half a character, which a
    JSON escape can spell) is encoded as UTF-8 would encode its code point."""
    raw = needle.encode('utf-8', 'surrogatepass')
    forms = set()
    for shift in range(3):
        encoded = base64.b64encode(bytes(shift) + raw).decode('ascii')
        inner = encoded[(8 * shift + 5) // 6 : 8 * (shift + len(raw)) // 6]
        forms |= {inner, inner.translate(_URL_SAFE)}
    return {form for form in forms if len(form) >= _MIN_BASE64}


def _decoded(code: str) -> str:
    """The character an escape's hex *code* spells (see _U_HEX), half a character alone as
    U+FFFD: as a CLI event that holds one is stored (see json_reading.whole_characters)."""
    halves = ''.join(chr(int(part, 16)) for part in code.split('\\u'))
    return halves.encode('utf-16-le', 'surrogatepass').decode('utf-16-le', 'replace')


def _units(text: str) -> Iterator[tuple[str, int, int]]:
    """Yield normalized text with its source span; a run of plain characters at once."""
    for unit in _UNIT.finditer(text):
        if unit['run']:
            yield unit['run'], unit.start(), unit.end()
            continue
        code = unit['u'] or unit['pct']
        char = _decoded(code) if code else '/' if unit['esc'] == '/' else unit.group()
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
    """Return credential-looking values found in *texts* (JSON escapes are decoded first).

    In a text that holds :data:`MARK` where a value was hidden, an assignment's value that
    holds one is the rest of a value glued to the hidden one: it is taken whatever its name or
    entropy. A value of marks alone shows nothing and is not taken."""
    found = set()
    for text in texts:
        text = _ESCAPE.sub(lambda m: _decoded(m[1]) if m[1] else _ESCAPED.get(m[2], m[2]), text)
        found |= {match.group() for match in _TOKEN.finditer(text)}
        found |= {value for match in _CARRIED.finditer(text) for value in match.groups() if value}
        # A line can end in `\r\n` (Windows, a terminal) or in `\r` alone (a progress bar) too. The
        # patterns above read the text as it is: a private key's base64 holds its own line ends.
        for name, value in _ASSIGNMENT.findall(text.replace('\r', '\n')):
            named = _GOES_ON.sub('', name) if _DECIMAL.fullmatch(value) else name
            if MARK in value:
                found.add(value)
            elif _REFERENCE.match(value) or value.lower() == name.lower():
                continue
            elif _SECRET_NAME.search(named) or _high_entropy(value):
                found.add(value)
    return {value for value in found if len(value) >= MIN_STREAM and value.replace(MARK, '')}


def found_in(
    texts: Sequence[str], groups: Iterable[Sequence[int]] = (), *, marked: bool = False
) -> set[str]:
    """Return the credential-looking values in *texts*, and in each group of their indices
    joined, where a token split over them is whole; with *marked*, only where :data:`MARK` is."""
    joined = (''.join(texts[index] for index in group) for group in groups)
    return secret_values(text for text in (*texts, *joined) if not marked or MARK in text)


def _forms(secret: str) -> set[str]:
    hexed = secret.encode('utf-8', 'surrogatepass').hex()  # as base64_forms encodes it
    return {secret, hexed, hexed.upper(), *base64_forms(secret)}


def _match(
    find: Callable[[str], Iterator[tuple[int, int]]],
    order: Sequence[int],
    units: list[list[tuple[str, int, int]]],
    texts: Sequence[str],
    spans: list[list[tuple[int, int]]],
) -> None:
    """Add each span *find* gives (see :meth:`LiteralSpans.find`) in the texts listed in
    *order*, read as one stream."""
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

    for begin, finish in find(''.join(stream)):
        (first, start, _), (last, _, end) = source(begin), source(finish - 1)
        for position in range(first, last + 1):
            index = order[position]
            spans[index].append(
                (start if position == first else 0, end if position == last else len(texts[index]))
            )


def _automaton(built: dict[frozenset[str], LiteralSpans], values: frozenset[str]) -> LiteralSpans:
    """The automaton of *values*, from *built* when a call before built it. *built* keeps the
    last few: most calls repeat a set (a run's own secrets), and a carrying one's set grows."""
    if values not in built:
        if len(built) == _AUTOMATA:
            del built[next(iter(built))]
        built[values] = LiteralSpans(values)
    return built[values]


def _redact(
    texts: Sequence[str],
    secrets: Collection[str],
    groups: Iterable[Sequence[int]],
    built: dict[frozenset[str], LiteralSpans],
) -> list[str]:
    forms = {
        normal
        for secret in secrets
        if len(secret) >= MIN_STREAM
        for form in _forms(secret)
        if len(normal := _normalized(form)) >= MIN_STREAM
    }
    short = {secret for secret in secrets if 0 < len(secret) < MIN_STREAM}
    numbers = {
        value
        for secret in secrets
        if _NUMBER.fullmatch(secret) and abs(value := float(secret)) >= 10 ** (MIN_STREAM - 1)
    }
    spans: list[list[tuple[int, int]]] = [[] for _ in texts]
    if forms:
        units = [list(_units(text)) for text in texts]
        # A form longer than all the texts read as one is in none of their streams.
        stream = sum(len(piece) for pieces in units for piece, _, _ in pieces)
        find = _automaton(built, frozenset(form for form in forms if len(form) <= stream)).find
        for order in (range(len(texts)), *groups):
            _match(find, order, units, texts, spans)
    written = _automaton(built, frozenset(short)).find if short else None
    clean = []
    for text, cuts in zip(texts, spans, strict=True):
        if numbers and _NUMBER.fullmatch(text) and float(text) in numbers:
            clean.append(MARK)
            continue
        if written:
            cuts.extend(written(text))
        merged: list[tuple[int, int]] = []
        for start, end in sorted(cuts):  # Matches overlap, in a stream and across streams.
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        for start, end in reversed(merged):
            text = text[:start] + MARK + text[end:]
        clean.append(text)
    return clean


class Scrub(Protocol):
    """Redact *texts* read as one stream, and each group of their indices as another."""

    def __call__(self, texts: Sequence[str], groups: Iterable[Sequence[int]] = ()) -> list[str]: ...


def redactor(
    secrets: Collection[str], *, detect: bool = True, carry: bool = False, again: bool = True
) -> Scrub:
    """Return a function that redacts *secrets* (read at each call: what a caller adds to a set
    it passed counts) and with *detect* any secret-looking value, across strings read as one
    stream, then again unless *again* is false (:class:`GluedHider`); *carry* keeps finds."""
    carried: set[str] = set()
    built: dict[frozenset[str], LiteralSpans] = {}

    def scrub(texts: Sequence[str], groups: Iterable[Sequence[int]] = ()) -> list[str]:
        groups = list(groups)
        known = carried.union(secrets)
        if not detect:
            return _redact(texts, known, groups, built)
        found = known | found_in(texts, groups)
        if carry:
            carried.update(found)
        return _redact(texts, found, groups, built)

    return GluedHider(scrub, carry=carry) if detect and again else scrub


class GluedHider:
    """*hide*, then :meth:`again`: what detection finds in each text it returned that holds a
    mark, and in their groups joined, is hidden too (a value glued to a hidden one, see
    :func:`secret_values`); *hide* or its caller read the rest. *carry* keeps it in `glued`."""

    def __init__(self, hide: Scrub, *, carry: bool = False) -> None:
        self.hide, self.carry, self.glued = hide, carry, set[str]()
        self._built: dict[frozenset[str], LiteralSpans] = {}

    def __call__(self, texts: Sequence[str], groups: Iterable[Sequence[int]] = ()) -> list[str]:
        return self.again(self.hide(texts, groups := list(groups)), groups)

    def again(self, clean: Sequence[str], groups: Iterable[Sequence[int]] = ()) -> list[str]:
        groups = list(groups)
        found = self.glued | found_in(clean, groups, marked=True)
        self.glued |= found if self.carry else set()
        return _redact(clean, found, groups, self._built) if found else list(clean)


def redact_text(text: str, secrets: Collection[str]) -> str:
    """Hide *secrets* and secret-looking values in one text."""
    return redactor(secrets)([text])[0]
