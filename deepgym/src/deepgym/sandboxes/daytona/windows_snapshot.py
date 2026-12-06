"""Snapshots of Daytona Windows sandboxes, which sessions boot: see :func:`save_snapshot`."""

from __future__ import annotations

from typing import TYPE_CHECKING

from deepgym.exceptions import SandboxError

if TYPE_CHECKING:
    from daytona import Sandbox

# Daytona waits 60 s by default for a sandbox to stop and for its snapshot; a Windows disk is
# 30 to 50 GB (stopping windows-large took 36 s, measured 2026-10-19), so it gets this long.
_SNAPSHOT_S = 1800


def save_snapshot(sandbox: Sandbox, name: str) -> None:
    """Save a Daytona Windows sandbox's disk as snapshot *name*, for sessions to boot.

    Daytona snapshots a Windows VM only while it is stopped: on a running one it refuses
    with "Filesystem-only snapshots require the VM sandbox to be stopped". So *sandbox* is
    stopped first, then snapshotted (measured 2026-10-19 on windows-large: 36 s to stop; a
    sandbox from the snapshot boots in 6 s). Build an image on a sandbox that isn't
    ephemeral: Daytona deletes an ephemeral one when it stops.

    Args:
        sandbox: A Daytona sandbox of class ``windows``, from ``Daytona().create()``.
        name: The snapshot's name, for :attr:`~deepgym.models.MultiTurnEnvironment.snapshot`.

    Raises:
        SandboxError: If *sandbox* is ephemeral, or Daytona fails to stop or snapshot it.
    """
    if sandbox.auto_delete_interval == 0:
        raise SandboxError(f'Sandbox {sandbox.id} is ephemeral: stopping it would delete it')
    try:
        sandbox.stop(timeout=_SNAPSHOT_S)
        sandbox.create_snapshot(name, timeout=_SNAPSHOT_S)
    except Exception as exc:
        raise SandboxError(f'Could not snapshot sandbox {sandbox.id} as {name}: {exc}') from exc
