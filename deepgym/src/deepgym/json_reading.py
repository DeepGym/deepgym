"""Read JSON that a verifier, a policy or code in a sandbox wrote."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any


def read_json(
    text: str | bytes,
    *,
    object_pairs_hook: Callable[[list[tuple[str, Any]]], Any] | None = None,
) -> Any:
    """Parse *text* as :func:`json.loads` does, with one error for text it can't read.

    Python's reader gives up on deep nesting with a RecursionError (on Python 3.10 and 3.11
    already at 5,000 levels), which a caller of a parse doesn't expect. Here that is a
    ValueError, as for any other text that isn't JSON. A whole number too large for a float
    still reads as an int: whoever turns it into a float checks it.

    Raises:
        ValueError: If *text* isn't JSON or is nested too deep to read.
    """
    try:
        return json.loads(text, object_pairs_hook=object_pairs_hook)
    except RecursionError as exc:
        raise ValueError('nested too deep to read') from exc
