"""Process groups this process starts on the host: a local judge, a local session's command.

Each starts in its own process group, so one kill takes it and everything it started.
:class:`Held` starts it held until :func:`watch_group` has it, which kills the group if
this process dies first.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from deepgym.solution_runtime import lock_over_forks

_RUNTIME = Path(__file__).with_name('solution_runtime.py')
_lock = lock_over_forks()
_watcher: subprocess.Popen | None = None
# Run as a prefix: wait for a byte on fd argv[1], then exec the rest. End of file instead,
# when the process that started it died or gave up first, runs nothing.
_HOLD = (
    'import os, sys; os.read(int(sys.argv[1]), 1) or os._exit(1); '
    'os.execvp(sys.argv[2], sys.argv[2:])'
)


def kill_group(group: int) -> None:
    """SIGKILL process group *group*; it may have ended just before.

    Once a group has no process left, the system can give its number to another program. So
    whoever keeps a number for later, as a local session does, drops it once its group is gone.
    """
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(group, signal.SIGKILL)


def watch_group(group: int) -> None:
    """Have process group *group* killed if this process ends before it does.

    A host killed outright (SIGKILL, a test runner's timeout) runs none of its cleanup, and
    a verifier stuck in a loop would run on, orphaned, with nothing to stop it. One watcher
    per process, the runtime's ``--watch``, holds the read end of a pipe that only this
    process writes to. The pipe closes however this process ends, on macOS too, and the
    watcher then kills every group it was given that still has a process, and nothing else.

    Raises:
        OSError: If the watcher can't be started or told.
    """
    global _watcher
    with _lock:
        # A watcher that died is started again. In a forked child poll() reads the parent's
        # watcher as ended, so the child gets its own.
        if _watcher is None or _watcher.poll() is not None:
            _watcher = subprocess.Popen(
                [sys.executable, '-I', '-B', str(_RUNTIME), '--watch'],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                # None of this process's variables: with a sandbox user in DEEPGYM_ISOLATION
                # the runtime's watcher would also kill every process that user runs.
                env={'DEEPGYM_ISOLATION': '{"kind": "none"}'},
                start_new_session=True,
            )
        _watcher.stdin.write(f'{group}\n'.encode())
        _watcher.stdin.flush()


class Held:
    """A command that starts held, and runs only once :meth:`release` has watched its group.

    Start :attr:`argv` with ``pass_fds=held.pass_fds`` and ``start_new_session=True``, then
    call :meth:`release` with the pid. A host killed in between, or one that leaves the
    ``with`` block without releasing it, leaves nothing running: the held process reads end
    of file and exits before the command starts.
    """

    def __init__(self, argv: Sequence[str]) -> None:
        self._go, self._release = os.pipe()
        self.pass_fds = (self._go,)
        self.argv = [sys.executable, '-I', '-S', '-c', _HOLD, str(self._go), *argv]

    def __enter__(self) -> Held:
        return self

    def __exit__(self, *_: object) -> None:
        os.close(self._go)
        os.close(self._release)

    def release(self, group: int) -> None:
        """Watch *group*, the held process's own (see :func:`watch_group`), then let it run.

        Raises:
            OSError: If the watcher can't be started or told. The command stays held.
        """
        watch_group(group)
        os.write(self._release, b'1')
