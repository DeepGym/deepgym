"""Hide credentials in stored CLI output, including encoded, split and secret-looking values.

Known secrets (a provider key, URL credentials) are matched in their raw, hex and base64
forms on a normalized stream: percent and JSON escapes are decoded, and whitespace,
quotes, commas, ``+``, backslashes and colour codes are dropped, across all the strings of one
record in order and across each JSON field's values in consecutive events. A key wrapped over
lines, split into adjacent JSON strings, printed over two stdout lines or with a match in it
marked, as ``grep --color`` does, still matches.
Values that look like credentials (see :mod:`deepgym.secret_finding`) are found as well. Each
found value is then redacted everywhere, or beside its name only when it came with it.
"""

from __future__ import annotations

import base64
import re
from bisect import bisect_right
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from typing import Protocol

from deepgym.literal_spans import LiteralSpans
from deepgym.named_values import COLOUR
from deepgym.secret_finding import MARK, MIN_STREAM, U_HEX, Beside, Found, decoded, found_in
from deepgym.secret_finding import secret_values as secret_values  # for old imports

# How many automata a redactor keeps for reuse (see _automaton).
_AUTOMATA = 8
# An automaton of more forms than this takes longer to build than a look for their starts.
_MANY_FORMS = 1000
_URL_SAFE = str.maketrans('+/', '-_')
# A base64 run shorter than one 4-character group also turns up in unrelated text.
_MIN_BASE64 = 4
_DROPPED = frozenset('"\'`,+\\')
# A value that is too short for the stream is replaced as written if so many characters of it are
# left there. Eight commas, a letter between them or not, are the empty cells of a table, and eight
# pluses a bar of `git diff --stat`. Of random passwords one in 14,000 has fewer left.
_LEFT = 4
_UNIT = re.compile(
    rf'(?P<run>[^\s"\'`,+\\%\x1b]+)|(?P<colour>{COLOUR.pattern})'
    rf'|\\u(?P<u>{U_HEX})|%(?P<pct>[0-9a-fA-F]{{2}})'
    r'|\\(?P<esc>[nrtbf"\'\\/])|.',
    re.S,
)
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


def _units(text: str) -> Iterator[tuple[str, int, int]]:
    """Yield normalized text with its source span; a run of plain characters at once."""
    for unit in _UNIT.finditer(text):
        if unit['run']:
            yield unit['run'], unit.start(), unit.end()
            continue
        code = unit['u'] or unit['pct']
        char = decoded(code) if code else '/' if unit['esc'] == '/' else unit.group()
        if not (unit['esc'] or unit['colour']) or char == '/':
            if not char.isspace() and char not in _DROPPED:
                yield char, unit.start(), unit.end()


def _normalized(text: str) -> str:
    return ''.join(piece for piece, _, _ in _units(text))


def _forms(secret: str) -> set[str]:
    hexed = secret.encode('utf-8', 'surrogatepass').hex()  # as base64_forms encodes it
    return {secret, hexed, hexed.upper(), *base64_forms(secret)}


def _match(
    finds: Sequence[Callable[[str], Iterator[tuple[int, int]]]],
    order: Sequence[int],
    units: list[list[tuple[str, int, int]]],
    texts: Sequence[str],
    spans: list[list[tuple[int, int]]],
) -> None:
    """Add each span that one of *finds* gives (see :meth:`LiteralSpans.find`) in the texts listed
    in *order*, read as one stream."""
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

    read = ''.join(stream)
    for begin, finish in (span for find in finds for span in find(read)):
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


def _starting(forms: set[str], streams: Iterable[str]) -> set[str]:
    """Those of *forms* whose first characters stand in one of the *streams*. No other is in one,
    and of a value's ten forms nearly always only the value itself is."""
    starts = {form[:MIN_STREAM] for form in forms}
    shown = {
        start
        for stream in streams
        for at in range(len(stream) - MIN_STREAM + 1)
        if (start := stream[at : at + MIN_STREAM]) in starts
    }
    return {form for form in forms if form[:MIN_STREAM] in shown}


def _redact(
    texts: Sequence[str],
    secrets: Collection[Found],
    groups: Iterable[Sequence[int]],
    built: dict[frozenset[str], LiteralSpans],
) -> list[str]:
    beside: dict[str, int] = {}  # a name with its value: how much of it is the name, which stays
    alone: list[str] = []
    for secret in secrets:
        if isinstance(secret, Beside):
            before, word = map(_normalized, secret)
            beside[before + word] = len(before)
        else:
            alone.append(secret)
    forms = {
        normal
        for secret in alone
        if len(secret) >= MIN_STREAM
        for form in _forms(secret)
        if len(normal := _normalized(form)) >= MIN_STREAM
    }
    # Replaced as written only. In the stream a value can be shorter than it is: aB3,x9Kz. But a
    # number is a count there: `input_tokens: 1,234,567`.
    short = {
        secret
        for secret in alone
        if 0 < len(secret) < MIN_STREAM
        or _LEFT <= len(left := _normalized(secret)) < MIN_STREAM
        and not _NUMBER.fullmatch(left)
    }
    numbers = {
        value
        for secret in alone
        if _NUMBER.fullmatch(secret) and abs(value := float(secret)) >= 10 ** (MIN_STREAM - 1)
    }
    spans: list[list[tuple[int, int]]] = [[] for _ in texts]
    if forms or beside:
        units = [list(_units(text)) for text in texts]
        # A form longer than all the texts read as one is in none of their streams.
        stream = sum(len(piece) for pieces in units for piece, _, _ in pieces)
        forms = {form for form in forms if len(form) <= stream}
        orders = [range(len(texts)), *groups]
        if len(forms) > _MANY_FORMS:
            read = (''.join(piece for at in order for piece, _, _ in units[at]) for order in orders)
            forms = _starting(forms, read)
        finds = [_automaton(built, frozenset(forms)).find]
        if beside:
            pairs = _automaton(built, frozenset(beside)).find
            finds.append(
                lambda text: ((at + beside.get(text[at:end], 0), end) for at, end in pairs(text))
            )
        for order in orders:
            _match(finds, order, units, texts, spans)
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
        # Joined once: a copy of the text for each mark would take minutes for a long log.
        ends = [0, *(end for _, end in merged)]
        starts = [*(start for start, _ in merged), len(text)]
        clean.append(MARK.join(text[end:start] for end, start in zip(ends, starts, strict=True)))
    return clean


class Scrub(Protocol):
    """Redact *texts* read as one stream, and each group of their indices as another."""

    def __call__(self, texts: Sequence[str], groups: Iterable[Sequence[int]] = ()) -> list[str]: ...


def redactor(
    secrets: Collection[Found], *, detect: bool = True, carry: bool = False, again: bool = True
) -> Scrub:
    """Return a function that redacts *secrets* (read at each call: what a caller adds to a set
    it passed counts) and with *detect* any secret-looking value, across strings read as one
    stream, then again unless *again* is false (:class:`GluedHider`); *carry* keeps finds."""
    carried: set[Found] = set()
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
        self.hide, self.carry, self.glued = hide, carry, set[Found]()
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
