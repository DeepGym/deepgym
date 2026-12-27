"""Redact JSON with :mod:`deepgym.redaction`: the keys, strings and chosen numbers of JSON
values, read as one stream, and a JSON text (a CLI's stdout line, a provider payload)
through its parse, written back as JSON only when redaction changed it."""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Iterable, Sequence

from pydantic import JsonValue

from deepgym.json_reading import json_container
from deepgym.json_walk import KeyPath, map_json, object_lines
from deepgym.redaction import GluedHider, Scrub, redactor
from deepgym.secret_finding import MARK, Found, found_in, secret_values
from deepgym.secret_names import tells_a_secret


def redact_json(
    values: Sequence[JsonValue],
    scrub: Scrub,
    *,
    texts: Callable[[KeyPath], bool] = lambda _path: True,
    keys: Callable[[KeyPath], bool] = lambda _path: True,
    numbers: Callable[[KeyPath], bool] = lambda _path: False,
) -> list[JsonValue]:
    """Scrub the keys and string values of JSON *values*, read in order as one stream: each
    string *texts* accepts by its path, and each key *keys* accepts by its value's path (by
    default, all of them). A number *numbers* accepts (by default, none) is read as its JSON
    text, and written as :data:`MARK` when scrubbing changes that: when it holds a found
    value, or equals a found number of eight or more digits (see :mod:`deepgym.redaction`).

    Each field's values are also read as one stream across all *values*, so a key split
    over consecutive events (two stdout lines, two text deltas) still matches. And what stands
    under a name for a secret is read once more with it, as JSON on a line: they are two strings
    here, and neither tells that the other belongs to it.
    """
    leaves: list[str] = []
    fields: dict[KeyPath, list[int]] = {}

    def collect(text: str, field: KeyPath, read: Callable[[KeyPath], bool] = texts) -> str:
        if read(field):
            fields.setdefault(field, []).append(len(leaves))
            leaves.append(text)
        return text

    def collect_key(name: str, path: KeyPath) -> str:
        if keys(path):
            leaves.append(name)
        return name

    for value in values:
        map_json(value, collect, collect_key, lambda n, at: collect(json.dumps(n), at, numbers))
    named = [
        line
        for value in values
        for line in object_lines(
            value, lambda path, text: tells_a_secret(path[-1], text) and texts(path)
        )
    ]
    groups = [group for group in fields.values() if len(group) > 1]
    clean = iter(scrub([*leaves, '\n'.join(named)], groups))  # the last one is only read

    def number_back(number: int | float, field: KeyPath) -> JsonValue:
        changed = numbers(field) and next(clean) != json.dumps(number)
        return MARK if changed else number

    return [
        map_json(
            value,
            lambda text, field: next(clean) if texts(field) else text,
            lambda name, path: next(clean) if keys(path) else name,
            number_back,
        )
        for value in values
    ]


def _strings(value: JsonValue) -> list[tuple[str, KeyPath | None]]:
    """Each key and string of *value* in the order :func:`redact_json` reads them, a string
    with its field's path and a key with None."""
    strings: list[tuple[str, KeyPath | None]] = []

    def text(string: str, path: KeyPath | None) -> str:
        strings.append((string, path))
        return string

    map_json(value, text, lambda name, _path: text(name, None))
    return strings


def hide_found(
    values: list[dict[str, JsonValue]],
    raw: list[JsonValue],
    kept: Collection[int],
    secrets: Collection[str],
    printed: str,
) -> tuple[GluedHider, frozenset[Found]]:
    """Redact *values* again from *raw*, the JSON they were read from, in one pass: *secrets*
    and every value detection finds in what the run printed, hidden wherever each shows, so
    values that overlap are hidden whole. In place: whoever holds these dicts (a CLI run's
    observers) sees them redacted.

    Detection reads *printed*, the run's whole output, as one text and as
    :func:`redact_output` reads it; each key and string of *raw*, and each field's strings
    joined across all of *raw*, across the values *kept* lists (by index) and within each
    value; and *values* as they were handed over, each with its own finds hidden, where a
    value can look like a credential only beside a hidden one (a token glued to the run's
    key). They are handed over not read again (see below): that would hide such a value
    there, where it is learned whole, and reading again here misses it when a value found
    elsewhere covers its start. Each value found is hidden in *raw* read as
    :func:`redact_json` reads it, and in the values *kept* lists read as one stream, which a
    value split around one not kept still shows. Detection then reads the hidden texts
    again, each alone and each field's strings joined as before (the kept stream joins keys
    to strings), where the rest of a value glued to a hidden one is found too (see
    :class:`~deepgym.redaction.GluedHider`), and what it finds there is hidden as well.

    Returns:
        What hid them, for the run's other copies (the output, redacted with it, needs no
        detection of its own but that second reading of its hidden texts), and the values
        hidden before it: what the second reading finds is in the first's ``glued``.
    """
    leaves: list[str] = []
    in_kept: list[int] = []  # which leaves the values *kept* lists hold
    fields: dict[tuple[object, ...], list[int]] = {}  # each stream's strings by field
    for at, value in enumerate(raw):
        taken = at in kept
        streams = [('all',), ('one', at), *([('kept',)] if taken else [])]
        for text, path in _strings(value):
            if taken:
                in_kept.append(len(leaves))
            for stream in streams if path is not None else ():
                fields.setdefault((*stream, path), []).append(len(leaves))
            leaves.append(text)
    field_groups = {tuple(group) for group in fields.values() if len(group) > 1}
    # Most texts come more than once, and give the same each time.
    read: set[tuple[str, bool]] = set()
    found = {*secrets, *found_in(leaves, field_groups, read=read), *secret_values([printed])}

    def learn(texts: Sequence[str], groups: Iterable[Sequence[int]] = ()) -> list[str]:
        # What holds a mark is found again below, where every value is hidden.
        found.update(value for value in found_in(texts, groups, read=read) if MARK not in value)
        return list(texts)

    redact_output(printed, learn)  # redacts nothing
    redact_json(values, learn)  # as handed over, and redacts nothing either
    orders = [*field_groups, in_kept] if 1 < len(in_kept) < len(leaves) else field_groups
    hide = redactor(found, detect=False)
    hidden = GluedHider(hide, carry=True)
    overwrite(values, raw, iter(hidden.again(hide(leaves, orders), field_groups)).__next__)
    return hidden, frozenset(found)


def redact_run(
    values: list[dict[str, JsonValue]],
    raw: list[JsonValue],
    kept: Collection[int],
    secrets: Collection[str],
    printed: str,
) -> tuple[str, frozenset[Found]]:
    """Redact a CLI run's events (see :func:`hide_found`) and what it *printed* (see
    :func:`redact_output`). Return that output, and every value hidden in them: the secrets,
    what detection found and what was glued to those. A run that ends well uses it, and so
    does one that fails, whose output is not kept."""
    hide, found = hide_found(values, raw, kept, secrets, printed)
    output = redact_output(printed, hide)  # what it finds glued goes in hide.glued
    return output, found | hide.glued


def overwrite(
    values: list[dict[str, JsonValue]], raw: Sequence[JsonValue], text: Callable[[], str]
) -> None:
    """Write each of *values* again, in place, as its *raw* parse with each key and string
    replaced by the next *text*: whoever holds these dicts (a CLI run's observers) sees it."""
    for value, source in zip(values, raw, strict=True):
        written = map_json(source, lambda *_: text(), lambda *_: text())
        if written != value:
            value.clear()
            value.update(written)


def json_rewritten(parsed: JsonValue, clean: JsonValue, raw_clean: str) -> str:
    """A JSON text whose parse, *parsed*, redaction turned into *clean*: its own redaction,
    *raw_clean*, when the parse is unchanged, else *clean* as compact JSON."""
    if clean == parsed:
        return raw_clean
    return json.dumps(clean, ensure_ascii=False, separators=(',', ':'))


def redact_output(text: str, scrub: Scrub) -> str:
    """Redact CLI stdout as events: each JSON object or array line, its numbers too, and
    other lines as ``stdout``.

    A line keeps its bytes only when neither its event nor its raw text has a secret. A
    changed JSON line is written as compact JSON from its parse (see :func:`json_rewritten`),
    a number that held a found value as :data:`MARK`; any other line falls back to its
    redacted text.
    """
    lines = text.split('\n')
    parsed = [json_container(line) for line in lines]
    events: list[JsonValue] = [
        {'stdout': line} if event is None else event for event, line in zip(parsed, lines)
    ]
    raw = scrub(lines)
    redacted = redact_json(events, scrub, numbers=lambda _path: True)
    for number, (event, clean) in enumerate(zip(events, redacted)):
        if parsed[number] is not None:
            lines[number] = json_rewritten(event, clean, raw[number])
        elif clean != event and isinstance(clean, dict):
            lines[number] = [*clean.values()][0]
        else:
            lines[number] = raw[number]
    return '\n'.join(lines)
