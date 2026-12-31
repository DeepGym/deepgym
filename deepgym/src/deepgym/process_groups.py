"""Process groups this process starts on the host: a local judge, a local session's command.

Each starts in its own process group, so one kill takes it and everything it started.
:class:`Held` starts it held until :func:`watch_group` has it, which kills the group if
this process dies first. :mod:`deepgym.process_output` reads what it prints.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import subprocess
import sys
from collections.abc import Sequence
from contextvars import ContextVar
from pathlib import Path

from deepgym.solution_runtime import _group_exists, lock_over_forks

EXIT_INTERRUPTED = 130
"""What a program exits with that Ctrl-C ended, ``deepgym`` too."""
INTERRUPTED_EXITS = (-signal.SIGINT, EXIT_INTERRUPTED)
"""How a program ends when it is interrupted: killed by SIGINT, or exiting for one itself."""
CUT_OFF_EXITS = tuple(code for stop in (1, 2, 15) for code in (-stop, 128 + stop))
"""The same for each of SIGHUP, SIGINT and SIGTERM. A terminal that closes, or whoever ends a
command, can send its signal to every program of it, as Ctrl-C does."""

_RUNTIME = Path(__file__).with_name('solution_runtime.py')
_lock = lock_over_forks()
_watcher: subprocess.Popen | None = None
_running: dict[int, Runs | None] = {}
"""The groups whose ``with Held`` block goes on, and of which pool's :class:`Runs` each is one."""
# Run as a prefix: wait for a byte on fd argv[1], then exec the rest. End of file instead,
# when the process that started it died or gave up first, runs nothing.
_HOLD = (
    'import os, sys; os.read(int(sys.argv[1]), 1) or os._exit(1); '
    'os.execvp(sys.argv[2], sys.argv[2:])'
)


def kill_group(group: int) -> None:
    """SIGKILL process group *group*; it may have ended just before.

    Once a group has no process left, the system can give its number to another program. So
    whoever kills one later, as a local session does, asks :func:`still_ours` first.
    """
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(group, signal.SIGKILL)


def kill_group_of(leader: subprocess.Popen | asyncio.subprocess.Process) -> None:
    """:func:`kill_group` for the one that *leader* began, if that still has a process."""
    if still_ours(leader):
        kill_group(leader.pid)


def ask_to_end(group: int) -> None:
    """SIGTERM process group *group*, which :func:`kill_group` would give no time to clean up.

    Python's ``multiprocessing`` needs that time. A helper of its own, which ignores SIGTERM, waits
    until the rest has ended and then deletes their semaphores and shared memory.
    """
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(group, signal.SIGTERM)


def kill_running() -> None:
    """Kill each group that :class:`Held` released and whose block goes on, as Ctrl-C asks for."""
    for group in tuple(_running):
        kill_group(group)


class Runs:
    """What the threads of one pool run. Ctrl-C can end that, and nothing else of this process."""

    def __init__(self) -> None:
        self.cut_off = False

    def end(self) -> None:
        """Kill the groups that these threads run. They start none any more."""
        self.cut_off = True
        for group, runs in tuple(_running.items()):
            if runs is self:
                kill_group(group)


runs_here: ContextVar[Runs | None] = ContextVar('runs_here', default=None)
"""The :class:`Runs` of the pool whose thread this is."""


def still_ours(leader: subprocess.Popen | asyncio.subprocess.Process) -> bool:
    """Whether the process group that *leader* began still has a process.

    The system gives out no number that a process, a group or a session has. So if a process has
    the number of *leader* after that was waited for, it is another program's, and the group ended.
    """
    if leader.returncode is not None and _process_exists(leader.pid):
        return False
    return _group_exists(leader.pid)


def _process_exists(pid: int) -> bool:
    """Whether a process has the number *pid*, perhaps one of another user."""
    try:
        os.kill(pid, 0)
    except OSError as exc:
        return isinstance(exc, PermissionError)
    return True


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
        self._ends = [self._go, self._release]
        self.pass_fds = (self._go,)
        self._group = 0
        self.argv = [sys.executable, '-I', '-S', '-c', _HOLD, str(self._go), *argv]

    def __enter__(self) -> Held:
        return self

    def __exit__(self, *_: object) -> None:
        _running.pop(self._group, None)
        self._close()

    def release(self, group: int) -> None:
        """Watch *group*, the held process's own (see :func:`watch_group`), then let it run, unless
        Ctrl-C has cut off what this thread runs.

        Raises:
            OSError: If the watcher can't be started or told. The command stays held.
        """
        watch_group(group)
        self._group = group
        _running[group] = runs = runs_here.get()
        if runs is None or not runs.cut_off:
            os.write(self._release, b'1')
        self._close()

    def _close(self) -> None:
        """Close each end of the pipe once, since another file can get its number right after.

        If this process has closed its standard input, the command has this pipe as its own. What
        reads that would wait for as long as the pipe is open.
        """
        while self._ends:
            os.close(self._ends.pop())
