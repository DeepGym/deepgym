"""Refuse a broken key before anything uses it."""

from __future__ import annotations

from deepgym.exceptions import ProviderUnavailableError


def check_key(name: str, key: str | None, *, tabs: bool = True) -> None:
    """Refuse *key*, what *name* holds, if it has a line break in it or another character that no
    key has and no client sends, such as a typographic quote. Spaces, and *tabs* if the client
    sends any, are for the client to judge: most accept one at either end.

    Raises:
        ProviderUnavailableError: If it has one. The error names *name*, never the key.
    """
    if not key:
        return
    if '\n' in key or '\r' in key:
        raise ProviderUnavailableError(f'{name} holds a line break. Set it again without one.')
    if not (key.isascii() and (key.replace('\t', ' ') if tabs else key).isprintable()):
        raise ProviderUnavailableError(f'{name} holds a character that no key has. Set it again.')
