"""Who waits for a place at E2B, whose accounts run only so many sandboxes at once: DeepGym does,
with a sandbox that the same call deletes again, as ``dg.run`` and ``dg.run_episode`` do. Such a
run ends by itself, and the next one gets its place.

What the caller's own code opens gets E2B's refusal at once. Only that code knows who plays it, and
a thread that waits could be the one that has to. So nothing waits while such a session is open."""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TypeVar

_T = TypeVar('_T')

NOBODY, AN_AGENT, ASYNCIO = range(3)
"""Who plays in a sandbox: nobody, as a verifier needs no one, an agent in the thread that opened
it, or asyncio's threads, as with a rollout of verl's."""


@dataclass(eq=False)
class Turn:
    """That of a run that needs a place, in the line of :mod:`deepgym.sandboxes.places`."""

    player: int
    make_room: Callable[[], object] | None
    """How a run that has begun deletes what it has open and needs no more."""
    waits: bool = True
    """Whether it stands in that line. If not, others can still count on it."""
    rollout: object = None
    """What it belongs to, if that can have more than one sandbox."""
    came: float = 0.0
    """When it first joined the line. It stands there by that, also if it comes back."""
    hoped: float = 0.0
    """When it last seemed likely that a place gets free. 0 stands for when it joins the line."""
    asks: bool = False

    def counts_on(self, other: Turn | None) -> bool:
        """Whether *other*, which has a place, ends even while this one waits.

        A session of the caller's own (None) may need this very thread. So may a rollout of
        verl's, if this is one of asyncio's: only such rollouts are opened in threads of their
        own. And an agent may be waiting for this one, if nobody plays here: it could have started
        that in a thread of its own, which nobody can see.
        """
        return other is not None and (bool(other.make_room) or other.player <= self.player)


turn: ContextVar[Turn | None] = ContextVar('turn', default=None)
"""That of the sandbox that is opened in this context, if DeepGym deletes that itself."""
agent_acts: ContextVar[bool] = ContextVar('agent_acts', default=False)
"""Whether an agent's code runs in this context."""


def when_free(
    open_: Callable[..., _T],
    /,
    *args: object,
    player: int = AN_AGENT,
    make_room: Callable[[], object] | None = None,
    rollout: object = None,
    **kwargs: object,
) -> _T:
    """Return what *open_* gives, which opens a sandbox for *player*, once there is a place.

    A run that has begun gives *make_room* and goes before the new ones. Else all places could
    belong to runs that wait for one more. One that can't make room says to which *rollout* it
    belongs, and doesn't wait if that has a place: ten of those would wait for each other. So would
    ten episodes in which the agent's code waits.
    """
    mine = Turn(player, make_room, waits=not agent_acts.get(), rollout=rollout)
    return _with(turn, mine, open_, args, kwargs)


def agents_code(run: Callable[..., _T], /, *args: object, **kwargs: object) -> _T:
    """Return what *run* gives, which is an agent's code."""
    return _with(agent_acts, True, run, args, kwargs)


def _with(var: ContextVar, value: object, run: Callable[..., _T], args: tuple, kwargs: dict) -> _T:
    token = var.set(value)
    try:
        return run(*args, **kwargs)
    finally:
        var.reset(token)
