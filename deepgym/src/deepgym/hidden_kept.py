"""Keep what a run hid inside the process: the values its copies hide, its secrets among them."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from pydantic import BaseModel, PrivateAttr

from deepgym.secret_finding import Found

_INTO: ContextVar[set[Found] | None] = ContextVar('hidden_into', default=None)


@contextmanager
def hidden_into(kept: set[Found]) -> Iterator[None]:
    """Add to *kept* what each CLI run started inside hides (see :func:`hand_over`), however
    it ends: well, failed, or failed in its cleanup after it ended well."""
    token = _INTO.set(kept)
    try:
        yield
    finally:
        _INTO.reset(token)


def hand_over(values: Iterable[Found]) -> None:
    """Add *values*, which a CLI run hides in its copies, to the set :func:`hidden_into` names."""
    if (kept := _INTO.get()) is not None:
        kept.update(values)


class HiddenKept(BaseModel):
    """A model that holds what a CLI run hid in a private attribute, read through
    :attr:`hidden`: no dump, repr, ``vars()``, ``dict()`` or iteration shows it. A copy in
    the process keeps it; a pickle leaves it out, so none of it reaches another process."""

    _hidden: set[Found] = PrivateAttr(default_factory=set)

    @property
    def hidden(self) -> set[Found]:
        """What the run hid (its secrets, what detection found and what was glued to those);
        on a session's trajectory, every CLI run's so far, which every redaction of the
        episode's records starts from. Live: a value added is hidden from then on."""
        return self._hidden

    def __getstate__(self) -> dict[Any, Any]:
        state = super().__getstate__()
        return {
            **state,
            '__pydantic_private__': {**state['__pydantic_private__'], '_hidden': set()},
        }

    def __setstate__(self, state: dict[Any, Any]) -> None:
        # Every load starts with an empty set. A pickle from before it (0.8.2) has no
        # private attributes at all: None.
        private = state.get('__pydantic_private__') or {}
        super().__setstate__({**state, '__pydantic_private__': {**private, '_hidden': set()}})
