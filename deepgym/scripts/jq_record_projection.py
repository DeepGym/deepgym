"""Project sibling array records without serializing their JSON again."""

import json
import re

_DECODER = json.JSONDecoder()
_SPACE = re.compile(r'[ \t\r\n]*')


def _array_start(source: str, parent: list[str | int]) -> int:
    start = _SPACE.match(source).end()
    if not parent:
        return start
    if len(parent) != 1 or not isinstance(parent[0], str) or source[start] != '{':
        raise ValueError('expected a root array or a top-level array field')
    pos = _SPACE.match(source, start + 1).end()
    found = None
    while source[pos] != '}':
        key, end = _DECODER.raw_decode(source, pos)
        colon = _SPACE.match(source, end).end()
        value = _SPACE.match(source, colon + 1).end()
        if key == parent[0]:
            if found is not None:
                raise ValueError(f'ambiguous array field: {key}')
            found = value
        _, end = _DECODER.raw_decode(source, value)
        pos = _SPACE.match(source, end).end()
        if source[pos] == ',':
            pos = _SPACE.match(source, pos + 1).end()
    if found is None:
        raise ValueError(f'missing array field: {parent[0]}')
    return found


def record_spans(source: str, paths: list[list[str | int]]) -> list[tuple[int, int]]:
    """Locate each intact source record, in its original order."""
    json.loads(source)  # Validate the whole document before walking its delimiters.
    if not paths or not paths[0]:
        raise ValueError('expected paths to sibling array records')
    parent = paths[0][:-1]
    array = _array_start(source, parent)
    if source[array] != '[':
        raise ValueError('record parent must be an array')
    pos = _SPACE.match(source, array + 1).end()
    spans = []
    while source[pos] != ']':
        _, end = _DECODER.raw_decode(source, pos)
        spans.append((pos, end))
        pos = _SPACE.match(source, end).end()
        if source[pos] == ',':
            pos = _SPACE.match(source, pos + 1).end()
    if paths != [[*parent, i] for i in range(len(spans))]:
        raise ValueError('paths must enumerate every sibling array record in source order')
    return spans


def project_array(source: str, paths: list[list[str | int]], group: list[int]) -> str:
    """Copy the records selected by original ordinal, in the order given by group."""
    spans = record_spans(source, paths)
    if any(type(i) is not int or not 0 <= i < len(spans) for i in group) or len(set(group)) != len(
        group
    ):
        raise ValueError('group must contain distinct original record ordinals')

    parts = [source[: spans[0][0]]]
    for slot, i in enumerate(group):
        if slot:
            parts.append(source[spans[slot - 1][1] : spans[slot][0]])
        start, end = spans[i]
        parts.append(source[start:end])
    parts.append(source[spans[-1][1] :])
    return ''.join(parts)
