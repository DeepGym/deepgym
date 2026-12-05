"""Walk JSON a verifier, a policy or code in a sandbox wrote, however deep it nests."""

from __future__ import annotations

from collections.abc import Callable

from pydantic import JsonValue

KeyPath = tuple[str, ...]
"""The object keys above a value, outermost first."""


def nesting(value: JsonValue) -> int:
    """How many lists and objects deep *value* goes (0 for text, a number, a bool or null),
    counted with a loop, as :func:`map_json` walks."""
    deepest = 0
    stack: list[tuple[JsonValue, int]] = [(value, 0)]
    while stack:
        node, above = stack.pop()
        if isinstance(node, list | dict):
            deepest = max(deepest, above + 1)
            children = node.values() if isinstance(node, dict) else node
            stack.extend((child, above + 1) for child in children)
    return deepest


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
