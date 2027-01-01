"""Say what a command waits for, so that nobody takes a long wait for a hang, and tell whoever is at
a terminal what comes next."""

from __future__ import annotations

import os
import shutil
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import datetime, timedelta, timezone
from typing import TextIO
from unicodedata import east_asian_width

from deepgym.case_text import written_out


def tell(line: str) -> None:
    """Show *line* to whoever waits at a terminal. One that is gone costs the command nothing."""
    with suppress(OSError):
        if sys.stderr is not None and sys.stderr.isatty():
            print(line, file=sys.stderr)


class Running:
    """What runs now and since when, for whoever reads *out*. On a terminal it is one line that
    renews itself each second and goes with the last run. Elsewhere, as in a file, each run gets a
    line when it starts. A closed output is None, and gets nothing."""

    def __init__(self, out: TextIO | None) -> None:
        self._out = out
        self._terminal = out is not None and out.isatty() and os.environ.get('TERM') != 'dumb'
        self._runs: list[tuple[str, float]] = []
        self._lock = threading.Lock()
        self._renewing = False
        self._width = 0

    @contextmanager
    def __call__(self, what: str) -> Iterator[None]:
        """In the block, *what* runs. Any thread may enter it."""
        run = written_out(what), time.monotonic()
        with self._lock:
            self._runs.append(run)
            if not self._terminal:
                now = datetime.now(timezone.utc)
                self._write(f'Running {run[0]} since {now:%Y-%m-%d %H:%M:%S} UTC\n')
            else:
                self._show()
                if not self._renewing:
                    self._renewing = True
                    threading.Thread(target=self._renew, daemon=True).start()
        try:
            yield
        finally:
            with self._lock:
                self._runs.remove(run)
                if self._terminal:  # Before the command prints anything else.
                    self._show()

    def end(self) -> None:
        """Write nothing more. What Ctrl-C ends would go on renewing the line."""
        with self._lock:
            self._out = None

    def _renew(self) -> None:
        """Renew the line each second until nothing runs."""
        while True:
            time.sleep(1)
            with self._lock:
                if not self._runs:
                    self._renewing = False
                    return
                self._show()

    def _show(self) -> None:
        """Write the line over the one that stands there. If nothing runs, that one goes."""
        now = time.monotonic()
        runs = [f'{what} ({timedelta(seconds=int(now - began))})' for what, began in self._runs]
        line = f'Running {", ".join(runs)}' if runs else ''
        # Python 3.10 says 0 for a terminal without a size, as some that a program opens.
        room = (shutil.get_terminal_size().columns or 80) - 1
        if _columns(line) > room:  # It would go on below, where the next one does not cover it.
            while line and _columns(line) > room - 3:
                line = line[:-1]
            line += '...'
        rest = ' ' * (self._width - _columns(line))
        self._write(f'\r{line}{rest}' + ('' if line else '\r'))
        self._width = _columns(line)

    def _write(self, text: str) -> None:
        if self._out is None:
            return
        with suppress(OSError, ValueError):  # Output that is gone must not cost a run.
            self._out.write(text)
            self._out.flush()


def _columns(text: str) -> int:
    """How many columns *text* takes on a terminal. A Chinese letter takes two."""
    return sum(2 if east_asian_width(char) in 'WF' else 1 for char in text)
