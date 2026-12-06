"""Redact JSON with :mod:`deepgym.redaction`: the keys, strings and chosen numbers of JSON
values, read as one stream, and a JSON text (a CLI's stdout line, a provider payload)
through its parse, written back as JSON only when redaction changed it."""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Iterable, Sequence

from pydantic import JsonValue

from deepgym.json_reading import json_object
from deepgym.json_walk import KeyPath, map_json
from deepgym.redaction import MARK, Scrub, redactor, secret_values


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
    over consecutive events (two stdout lines, two text deltas) still matches.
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
    clean = iter(scrub(leaves, [group for group in fields.values() if len(group) > 1]))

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


def redact_in_place(values: list[dict[str, JsonValue]], raw: list[JsonValue], scrub: Scrub) -> None:
    """Redact *values* again from *raw*, the JSON they were redacted from, read as one
    stream, so a value found in one is hidden in all of them. In place: whoever holds these
    dicts (a CLI run's observers) sees them redacted."""
    for value, clean in zip(values, redact_json(raw, scrub), strict=True):
        if clean != value:
            value.clear()
            value.update(clean)


def hide_found(
    values: list[dict[str, JsonValue]],
    raw: list[JsonValue],
    secrets: Collection[str],
    printed: str,
) -> None:
    """Hide in *values*, already redacted, *secrets* and every value detection finds in what
    a run printed: in *raw*, the JSON *values* came from, read as :func:`redact_json` reads
    it (each key and string, and each field's strings joined), and in *printed*, its whole
    output, lines that are no JSON object included. Read as one stream, in place, as
    :func:`redact_in_place`; it only adds :data:`MARK`. A value only *printed* shows is
    hidden in a second pass, so it takes nothing from what the first one hides."""
    learned = set(secrets)

    def learn(texts: Sequence[str], groups: Iterable[Sequence[int]] = ()) -> list[str]:
        # What a carrying redactor finds and keeps: in each text, and each group joined.
        joined = [''.join(texts[index] for index in group) for group in groups]
        learned.update(secret_values([*texts, *joined]))
        return list(texts)

    redact_json(raw, learn)  # learns, and redacts nothing
    redact_in_place(values, values, redactor(learned))
    if printed_only := secret_values([printed]) - learned:
        redact_in_place(values, values, redactor(printed_only, detect=False))


def json_rewritten(parsed: JsonValue, clean: JsonValue, raw_clean: str) -> str:
    """A JSON text whose parse, *parsed*, redaction turned into *clean*: its own redaction,
    *raw_clean*, when the parse is unchanged, else *clean* as compact JSON."""
    if clean == parsed:
        return raw_clean
    return json.dumps(clean, ensure_ascii=False, separators=(',', ':'))


def redact_output(text: str, scrub: Scrub) -> str:
    """Redact CLI stdout as events: each JSON object line, its numbers too, and other lines
    as ``stdout``.

    A line keeps its bytes only when neither its event nor its raw text has a secret. A
    changed JSON line is written as compact JSON from its parse (see :func:`json_rewritten`),
    a number that held a found value as :data:`MARK`; any other line falls back to its
    redacted text.
    """
    lines = text.split('\n')
    parsed = [json_object(line) for line in lines]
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
