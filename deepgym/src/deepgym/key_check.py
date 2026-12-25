"""Refuse a broken key before anything uses it."""

from __future__ import annotations

from deepgym.exceptions import DeepGymError


def check_key(name: str, key: str | None) -> None:
    """Refuse *key*, what *name* holds, if it has a line break in it. Spaces and tabs are for the
    client to judge: most accept one at either end.

    Raises:
        DeepGymError: If it has one. The error names *name*, never the key.
    """
    if key and ('\n' in key or '\r' in key):
        raise DeepGymError(f'{name} holds a line break. Set it again without one.')
