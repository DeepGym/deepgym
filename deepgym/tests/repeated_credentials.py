"""Errors that repeat a credential. Each credential is made up, and put together here, so that no
file holds a text that looks like one."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from deepgym.redaction import MARK

_KEY = 'e2b_' + '0a1b2c3d' * 5
_TOKEN = 'as-' + 'Ab1c' * 5 + 'Zz'
_PASSWORD = 'pass' + 'Word' + '9' * 6


@dataclass(frozen=True)
class Repeated:
    """What an error *said*, and the *credential* in it."""

    said: str
    credential: str

    def hidden_in(self, text: str | None) -> bool:
        """Whether *text* holds the error, but not its credential."""
        return text is not None and MARK in text and self.credential not in text


_ERRORS = {
    'key': Repeated(f"bad value: '{_KEY}\n'", _KEY),
    'token': Repeated(f"bad value: '{_TOKEN}\\n'", _TOKEN),
    'url': Repeated('no answer from http://me:' + _PASSWORD + '@db:9/x', _PASSWORD),
}


@pytest.fixture(name='repeated', params=_ERRORS.values(), ids=_ERRORS)
def repeated_fixture(request: pytest.FixtureRequest) -> Repeated:
    """An error's text with a credential in it."""
    return request.param
