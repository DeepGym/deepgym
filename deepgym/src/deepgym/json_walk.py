"""Walk JSON a verifier, a policy or code in a sandbox wrote, however deep it nests."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator

from pydantic import JsonValue

KeyPath = tuple[str, ...]
"""The object keys above a value, outermost first."""
_CONTAINERS = {list, dict}
"""The types that JSON nests in. Its reader makes no subclass of them."""


def nesting(value: JsonValue) -> int:
    """How many lists and objects deep *value* goes (0 for text, a number, a bool or null),
    counted with a loop, one level after the other."""
    levels = 0
    level: list[JsonValue] = [[value]]  # A list around it, which does not count.
    while level := [
        child
        for node in level
        for child in (node.values() if type(node) is dict else node)
        if type(child) in _CONTAINERS
    ]:
        levels += 1
    return levels


def object_lines(value: JsonValue, take: Callable[[KeyPath, str], bool]) -> Iterator[str]:
    """Each object in *value* as a line of JSON, with the strings right under its keys that *take*
    accepts by their path and their text, and that are one line themselves, whatever blanks and
    line ends stand around it. A loop, as :func:`map_json` is."""
    stack: list[tuple[JsonValue, KeyPath]] = [(value, ())]
    while stack:
        node, path = stack.pop()
        if isinstance(node, list):
            stack.extend((item, path) for item in node)
        elif isinstance(node, dict):
            stack.extend((item, (*path, name)) for name, item in node.items())
            strings = {
                name: line
                for name, text in node.items()
                if isinstance(text, str)
                and '\n' not in (line := text.strip())
                and take((*path, name), line)
            }
            if strings:
                yield json.dumps(strings, ensure_ascii=False)


def map_json(
    value: JsonValue,
    text: Callable[[str, KeyPath], str],
    key: Callable[[str, KeyPath], str] = lambda name, _path: name,
    number: Callable[[int | float, KeyPath], JsonValue] = lambda value, _path: value,
) -> JsonValue:
    """Return a copy of *value* with each string replaced by ``text(string, path)``, each
    object key by ``key(name, path)`` (the path of its value) and each number, not a bool,
    by ``number(value, path)``, called in document order: a key just before its value.

    A loop, not recursion: JSON nested deeper than Python's stack (which a reader can still
    parse) can't make it raise RecursionError. Two keys *key* maps to one keep the later
    value at the first one's place, as building the object anew would.
    """
    root: list[JsonValue] = []
    # Each value still to copy: where it sits, and the copy it goes into, under its key
    # when that copy is an object (None in a list).
    stack: list[tuple[JsonValue, KeyPath, list[JsonValue] | dict[str, JsonValue], str | None]]
    stack = [(value, (), root, None)]
    while stack:
        node, path, into, name = stack.pop()
        slot = '' if name is None else key(name, path)  # a key's turn comes before its value's
        copy: JsonValue
        if isinstance(node, str):
            copy = text(node, path)
        elif isinstance(node, list):
            copy = []
            stack.extend((item, path, copy, None) for item in reversed(node))
        elif isinstance(node, dict):
            copy = {}
            stack.extend((item, (*path, k), copy, k) for k, item in reversed(node.items()))
        elif isinstance(node, int | float) and not isinstance(node, bool):
            copy = number(node, path)
        else:
            copy = node
        if isinstance(into, list):
            into.append(copy)
        else:
            into[slot] = copy
    return root[0]
