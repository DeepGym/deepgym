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
import time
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

INTERRUPTED = 'The command was interrupted'
"""Why a run that such a stop has cut off has no verdict."""
_CUT_OFF_WORDS = ('KeyboardInterrupt', 'context canceled')
"""What Python and Docker's CLI print if a signal ends them. Their exit code can then be 1."""
STOP_SHOWS_S = 1
"""How long after the first program that a stop of everything ends the watcher may still run. The
signals go out one by one, and a script that sends them takes its time."""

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
    told = f'{group}\n'.encode()
    with _lock:
        try:
            watcher().stdin.write(told)
        except BrokenPipeError:  # A stop has ended it just now.
            _watcher.wait()
            watcher().stdin.write(told)


def watcher() -> subprocess.Popen:
    """The watcher of this process (see :func:`watch_group`), started if none runs.

    Raises:
        OSError: If it can't be started.
    """
    global _watcher
    with _lock:
        # A watcher that died is started again. In a forked child poll() reads the parent's
        # watcher as ended, so the child gets its own.
        if _watcher is None or _watcher.poll() is not None:
            _watcher = subprocess.Popen(
                [sys.executable, '-I', '-B', str(_RUNTIME), '--watch'],
                bufsize=0,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                # None of this process's variables: with a sandbox user in DEEPGYM_ISOLATION
                # the runtime's watcher would also kill every process that user runs.
                env={'DEEPGYM_ISOLATION': '{"kind": "none"}'},
                start_new_session=True,
            )
        return _watcher


def watcher_if_any() -> subprocess.Popen | None:
    """The :func:`watcher`, or None where none can run. A container works there all the same."""
    # A frozen program is its own sys.executable, and would do all its work once more.
    if sys.platform == 'win32' or getattr(sys, 'frozen', False) or not sys.executable:
        return None
    with contextlib.suppress(OSError):
        return watcher()
    return None


def looks_cut_off(code: int, stderr: str) -> bool:
    """Whether a signal may have ended the program that exited with *code* and printed *stderr*."""
    return code in CUT_OFF_EXITS or any(words in stderr for words in _CUT_OFF_WORDS)


def was_stopped(witness: subprocess.Popen, *, wait: bool) -> bool:
    """Whether a stop of everything came since *witness* was this process's :func:`watcher`, as
    ``systemctl stop`` sends its signal to each process of a service. What such a stop ends looks
    as if an answer had ended it, but no answer in a sandbox reaches the watcher.

    With *wait*, which is for a program that :func:`looks_cut_off`, the watcher's end may still
    come."""
    until = time.monotonic() + (STOP_SHOWS_S if wait or _has_a_signal(witness) else 0)
    while True:
        late = time.monotonic() >= until  # Not after the look: it may end while this is held up.
        with _lock:  # If two threads ask at once, Popen tells one that the watcher still runs.
            code = witness.poll()
        if code is not None or late:
            return code in CUT_OFF_EXITS
        time.sleep(0.01)


def _has_a_signal(process: subprocess.Popen) -> bool:
    """Whether a signal is on its way to *process*, or has just ended it. Linux says so, and takes
    longer over the end of a Python than over that of Docker's CLI."""
    with contextlib.suppress(OSError):
        for line in Path(f'/proc/{process.pid}/status').read_text().splitlines():
            if line.startswith('ShdPnd:'):
                return int(line.split()[1], 16) != 0
    return False


class Held:
    """A command that starts held, and runs only once :meth:`release` has watched its group.

    Start :attr:`argv` with ``pass_fds=held.pass_fds`` and ``start_new_session=True``, then
    call :meth:`release` with the pid. A host killed in between, or one that leaves the
    ``with`` block without releasing it, leaves nothing running: the held process reads end
    of file and exits before the command starts.

    :attr:`watcher` is the :func:`watcher` of before the start, for :func:`was_stopped`.

    Raises:
        OSError: If no watcher runs and none can be started.
    """

    def __init__(self, argv: Sequence[str]) -> None:
        self.watcher = watcher()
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
