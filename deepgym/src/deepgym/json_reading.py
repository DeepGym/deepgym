"""Read JSON that a verifier, a policy or code in a sandbox wrote, and the host's own JSON
files (environment folders, registries, dataset manifests and verdicts, traces, build records
and sessions, label files)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any, TypeVar

from pydantic import JsonValue

from deepgym.json_walk import KeyPath, map_json, nesting

_DEEPEST = 10_000
"""The most levels of JSON that are read: the limit that Python itself had until 3.13. From 3.14 on
it reads as deep as the stack allows, and that is deeper than it compares and writes."""
_TOO_DEEP = 'nested too deep to read'
# Half a character: a lone surrogate, which a JSON escape can spell and no UTF-8 text can hold.
_HALF = re.compile('[\ud800-\udfff]')

_Value = TypeVar('_Value')


def whole_text(text: _Value) -> _Value:
    """*text* with each half a character as U+FFFD, as invalid UTF-8 reads, so it can be stored.
    Two halves side by side that make one character, as a stream can leave them, become it.
    What is no string, such as bytes, comes back as it is."""
    if not isinstance(text, str) or not _HALF.search(text):
        return text
    return text.encode('utf-16-le', 'surrogatepass').decode('utf-16-le', 'replace')


def whole_json(value: JsonValue) -> JsonValue:
    """*value* with its keys and strings as :func:`whole_text` gives them."""

    def whole(string: str, _path: KeyPath) -> str:
        return whole_text(string)

    return map_json(value, whole, whole)


def whole_characters(value: JsonValue, text: str) -> JsonValue:
    """*value*, read from JSON *text*, as :func:`whole_json` gives it. Walked only when *text*
    escapes a character."""
    return whole_json(value) if '\\u' in text else value


def read_json(
    text: str | bytes,
    *,
    object_pairs_hook: Callable[[list[tuple[str, Any]]], Any] | None = None,
) -> Any:
    """Parse *text* as :func:`json.loads` does, with one error for text it can't read.

    Python's reader gives up on deep nesting with a RecursionError (on Python 3.10 and 3.11
    already at 1,000 levels), which a caller of a parse doesn't expect. Here that is a
    ValueError, as for any other text that isn't JSON, and so is what nests deeper than
    :data:`_DEEPEST`. A whole number too large for a float still reads as an int: whoever turns
    it into a float checks it.

    Raises:
        ValueError: If *text* isn't JSON or is nested too deep to read.
    """
    try:
        value = json.loads(text, object_pairs_hook=object_pairs_hook)
    except RecursionError as exc:
        raise ValueError(_TOO_DEEP) from exc
    if len(text) > 2 * _DEEPEST and nesting(value) > _DEEPEST:  # Each level takes two brackets.
        raise ValueError(_TOO_DEEP)
    return value


def read_json_whole(text: str) -> Any:
    """Parse *text* as :func:`read_json` does, with U+FFFD for each half a character (see
    :func:`whole_characters`), so that what it holds can be stored and sent."""
    return whole_characters(read_json(text), text)


CUT = '<nested too deep>'
"""What :func:`read_json_cut` puts in place of a list or object nested too deep."""
# A JSON string (escapes included) or a bracket outside one. The closing quote is optional:
# a string that never closes (a line cut mid-event) then matches once, to the end, instead
# of being scanned again from every quote in it, which took time quadratic in its length.
_TOKENS = re.compile(r'"(?:[^"\\]|\\.)*"?|[][{}]', re.DOTALL)


def read_json_cut(text: str, deepest: int) -> Any:
    """Parse *text* as :func:`read_json` does, with each list or object nested deeper than
    *deepest* levels replaced by :data:`CUT`: the fields above them read as written, however
    deep the text nests. The brackets are found with a loop, not recursion.

    Raises:
        ValueError: If *text* isn't JSON.
    """
    kept: list[str] = []
    depth = resume = 0
    for token in _TOKENS.finditer(text):
        bracket = token.group()
        if bracket in ('[', '{'):
            depth += 1
            if depth == deepest + 1:
                kept.append(text[resume : token.start()])
                resume = token.start()
        elif bracket in (']', '}'):
            if depth == deepest + 1:
                kept.append(json.dumps(CUT))
                resume = token.end()
            depth -= 1
    kept.append(text[resume:])
    return read_json(''.join(kept))


def _unique_keys(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    if len({key for key, _ in pairs}) != len(pairs):
        raise ValueError('duplicate key')  # The parse would drop the earlier value.
    return dict(pairs)


def json_container(text: str) -> dict[str, JsonValue] | list[JsonValue] | None:
    """The JSON object or array *text* holds (see :func:`whole_characters`), or None when it
    holds neither or a duplicate key hides text."""
    try:
        value = read_json(text, object_pairs_hook=_unique_keys)
    except ValueError:
        return None
    return whole_characters(value, text) if isinstance(value, dict | list) else None


def json_object(text: str) -> dict[str, JsonValue] | None:
    """The JSON object *text* holds, or None when it holds none or a duplicate key hides text."""
    value = json_container(text)
    return value if isinstance(value, dict) else None


def json_dict(value: JsonValue, label: str) -> dict[str, JsonValue]:
    """*value*, read JSON, when it is an object; else a ValueError that names it *label*."""
    if not isinstance(value, dict):
        raise ValueError(f'{label} must be a JSON object')
    return value
