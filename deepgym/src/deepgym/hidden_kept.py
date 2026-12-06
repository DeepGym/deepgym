"""Keep what a run hid inside the process: the values its copies hide, its secrets among them."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, PrivateAttr


class HiddenKept(BaseModel):
    """A model that holds what a CLI run hid in a private attribute, read through
    :attr:`hidden`: no dump, repr, ``vars()``, ``dict()`` or iteration shows it. A copy in
    the process keeps it; a pickle leaves it out, so none of it reaches another process."""

    _hidden: set[str] = PrivateAttr(default_factory=set)

    @property
    def hidden(self) -> set[str]:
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
