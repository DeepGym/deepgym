"""A command's script, run in this machine's bash as E2B's daemon runs it, but by the test's clock:
what it does takes no time there, and where it sleeps, it does so by that clock."""

from __future__ import annotations

import contextlib
import itertools
import math
import os
import re
import signal
import subprocess
import threading
import time
import types
from collections.abc import Mapping
from concurrent.futures import Future, InvalidStateError
from pathlib import Path
from typing import IO

from tests.e2b_clock import STUCK_S, Clock

# One in a loop waits for something that this machine does, in its time.
_SLEEP = re.compile(r'(?<!do )\bsleep ([\d.]+)(?P<beside> &)?')
_DEADLINE = re.compile(r'(?<=/timeout --kill-after=2 )[\d.]+')
_NUMBERS = itertools.count()


class SandboxException(Exception):  # noqa: N818
    """E2B's, which its other errors are too."""


class ExitError(SandboxException):
    """E2B's CommandExitException."""

    def __init__(self, stdout: str, stderr: str, exit_code: int) -> None:
        super().__init__(exit_code)
        self.stdout, self.stderr, self.exit_code = stdout, stderr, exit_code


def _read(pipe: IO[bytes], into: bytearray) -> None:
    with pipe:
        into.extend(pipe.read())


class Process:
    """A command's script. Where it sleeps, it leaves a file in *folder* and waits for a line. A
    thread of the *clock*'s gives it that when the time is over, or none if the command's deadline
    came first: the command then exits as coreutils' ``timeout`` ends one, which itself waits by
    this machine's clock and so gets no deadline here. Once this is made, the script has done all
    that it does before it sleeps. If the tests are killed, nobody holds the other end of the line,
    and it ends too. As E2B's, it is in a login shell, whose home folder is ``home`` beside
    *folder*. It gets *envs* and nothing of the tests' own environment but PATH."""

    def __init__(self, script: str, clock: Clock, folder: Path, envs: Mapping[str, str]) -> None:
        self.args = ['-l', '-c', script]
        self._clock, self._folder = clock, folder
        self._sleeps: list[tuple[Path, float, bool]] = []
        deadline = _DEADLINE.search(script)
        ends = deadline and 'trap "" TERM' not in script  # that one ignores its deadline
        self._until = clock.monotonic() + (float(deadline[0]) if ends else math.inf)
        script = _DEADLINE.sub('86400', _SLEEP.sub(self._waits, script))
        self._bash = subprocess.Popen(
            ['/bin/bash', '-l', '-c', f'exec 9<&0 </dev/null\n{script}'],
            env={'PATH': os.environ['PATH'], 'HOME': str(folder.with_name('home')), **envs},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            start_new_session=True,
        )
        self.pid = self._bash.pid
        self._printed = (bytearray(), bytearray())
        pipes = (self._bash.stdout, self._bash.stderr)
        self._readers = [
            threading.Thread(target=_read, args=each) for each in zip(pipes, self._printed)
        ]
        for reader in self._readers:
            reader.start()
        self._over: Future[None] = Future()
        self._there = threading.Event()  # it sleeps for the first time, or is over
        clock.Thread(target=self._run).start()
        assert self._there.wait(STUCK_S), 'it neither sleeps nor ends'

    def _waits(self, sleep: re.Match[str]) -> str:
        """What stands in the script in place of *sleep*."""
        asleep, beside = self._folder / str(next(_NUMBERS)), sleep['beside'] or ''
        self._sleeps.append((asleep, float(sleep[1]), bool(beside)))
        return f'{{ : >{asleep}; read _ <&9 || exit 124; }}{beside}'

    def _run(self) -> None:
        for asleep, seconds, beside in self._sleeps:
            if not self._comes_to(asleep):
                break
            self._there.set()
            left = math.inf if beside else self._until - self._clock.monotonic()
            self._clock.sleep(min(seconds, left))
            if seconds > left:
                self._bash.stdin.close()
            else:
                with contextlib.suppress(BrokenPipeError):  # it was killed there
                    self._bash.stdin.write(b'\n')
        for reader in self._readers:  # until every holder of its output is done
            reader.join()
        self._bash.wait()
        self._bash.stdin.close()
        self._end()

    def _comes_to(self, asleep: Path) -> bool:
        """Wait until the script sleeps there. False if it ended before."""
        while not asleep.exists():
            if self._bash.poll() is not None and not any(r.is_alive() for r in self._readers):
                return False
            time.sleep(0.001)
        return True

    def _end(self) -> None:
        with contextlib.suppress(InvalidStateError):  # it was killed, and done all the same
            self._over.set_result(None)
        self._there.set()

    def ended(self) -> bool:
        return self._over.done()

    def wait(self, seconds: float) -> bool:
        """Wait up to *seconds* for the process to end, and return whether it did."""
        self._clock.wait((self._over,), seconds)
        return self.ended()

    def result(self, printed: bool) -> types.SimpleNamespace:
        """Return E2B's end of the process, with what it printed if *printed*, raising for a
        non-zero exit as the SDK does."""
        code = self._bash.returncode
        exit_code = -1 if code < 0 else code
        stdout, stderr = (bytes(p).decode() for p in self._printed) if printed else ('', '')
        if exit_code:
            raise ExitError(stdout, stderr, exit_code)
        return types.SimpleNamespace(exit_code=0, stdout=stdout, stderr=stderr)

    def kill_script(self) -> None:
        """Kill the script's bash alone: what it started runs on."""
        while self._starts_more():
            time.sleep(0.001)
        with contextlib.suppress(ProcessLookupError):
            os.kill(self.pid, signal.SIGKILL)
        self._bash.wait()

    def _starts_more(self) -> bool:
        """Whether the script's bash is at work, and does not yet wait for what it started. On a
        busy machine, the first program of a pipeline can sleep before the last one is started."""
        ps = ['ps', '-o', 'stat=', '-p', str(self.pid)]
        return subprocess.run(ps, capture_output=True, text=True).stdout.startswith(('R', 'D', 'U'))

    def kill_at_deadline(self) -> None:
        """Kill the script's bash alone, as E2B's daemon does at the stream's deadline, and
        end the process there, whatever still holds its output."""
        self.kill_script()
        self._end()

    def stop(self) -> None:
        # macOS refuses to signal a group whose processes have all exited.
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self.pid, signal.SIGKILL)
        self._bash.wait()
        self._bash.stdin.close()
        for reader in self._readers:
            reader.join(5)
        self._end()
