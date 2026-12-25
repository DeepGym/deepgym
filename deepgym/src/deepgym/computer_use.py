"""Computer-use environments: agents drive a real desktop in a sandbox.

The agent sees screenshots and acts with mouse and keyboard. The final verifier
runs inside the same sandbox and checks the resulting state (files, app state,
browser URL via Chromium's debug port), never pixels. On a Windows desktop
(``os='windows'``) it runs in a Linux sandbox of its own, over the work directory
(see :class:`~deepgym.windows_session.WindowsBackend`).
"""

from __future__ import annotations

from typing import Literal

from deepgym.models import GUI_ACTIONS, ActionType, MultiTurnEnvironment


class ComputerUseEnvironment(MultiTurnEnvironment):
    """A multi-turn environment with a desktop and GUI-only actions by default."""

    type: Literal['computer-use'] = 'computer-use'  # type: ignore[assignment]
    """Environment type discriminator."""

    desktop: bool = True
    """Computer-use environments always get a desktop."""

    allowed_actions: frozenset[ActionType] = frozenset({*GUI_ACTIONS, 'done'})
    """GUI only, so the agent can't skip the interface with a shell."""


def desktop_requirement(env: MultiTurnEnvironment, backend: str) -> str | None:
    """Return the required provider flags if this backend cannot run the desktop."""
    if not env.desktop or backend == 'daytona':
        return None
    # E2B would boot its standard desktop, without the software in a Daytona snapshot.
    if env.os == 'windows' or (env.snapshot and not env.image):
        return '--mode daytona'
    return None if backend == 'e2b' else '--mode daytona or --mode e2b'
