"""save_snapshot on a Daytona Windows sandbox, against a stand-in VM that refuses a snapshot
while it runs, as Daytona does."""

import types

import pytest

from deepgym.exceptions import SandboxError
from deepgym.sandboxes.daytona import save_snapshot

daytona = pytest.importorskip('daytona')


def _vm(ephemeral: bool = False) -> tuple[types.SimpleNamespace, list[object]]:
    """A Daytona Windows sandbox that refuses a snapshot while running, as Daytona does."""
    calls: list[object] = []
    vm = types.SimpleNamespace(
        id='vm', state='started', auto_delete_interval=0 if ephemeral else -1
    )

    def stop(timeout: float) -> None:
        calls.append('stop')
        vm.state = 'stopped'

    def create_snapshot(name: str, timeout: float) -> None:
        if vm.state != 'stopped':
            raise daytona.DaytonaError('Filesystem-only snapshots require the VM to be stopped')
        calls.append(('snapshot', name))

    vm.stop, vm.create_snapshot = stop, create_snapshot
    return vm, calls


def test_a_snapshot_is_taken_of_the_stopped_vm() -> None:
    vm, calls = _vm()

    save_snapshot(vm, 'gym')

    assert calls == ['stop', ('snapshot', 'gym')]


def test_an_ephemeral_sandbox_is_not_stopped_for_a_snapshot() -> None:
    vm, calls = _vm(ephemeral=True)

    with pytest.raises(SandboxError, match='ephemeral'):
        save_snapshot(vm, 'gym')
    assert calls == []
