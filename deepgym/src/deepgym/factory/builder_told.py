"""What a headless build says of the checks that its agent asks for, as nobody sees its screen."""

from __future__ import annotations

import contextlib
import select
import sys
import textwrap
import threading
import time
from collections.abc import Callable
from datetime import datetime

from deepgym.factory.build_ending import why
from deepgym.process_groups import runs_here
from deepgym.qa import QAReport
from deepgym.qa.evidence import printable
from deepgym.qa.report import MUTANTS_CHECK

_SHORT_S = 10.0
"""A check that ends before that gets no line."""
_WIDTH = 200
"""How many characters of what a check found its line holds. The agent has the whole report, and the
workspace keeps that in ``qa/``."""


class Told:
    """A *gate* that says when it has begun to check a gym, with *mode*, and what it found."""

    def __init__(self, gate: Callable[..., QAReport], mode: str) -> None:
        self._gate = gate
        self._mode = mode
        self._number = 1
        self._long = 'That can take many minutes.'
        self._waiting: list[str] = []
        """Lines that the terminal took none of yet."""

    def __call__(self, *asked: object, **more: object) -> QAReport:
        began, start, told = datetime.now(), time.monotonic(), threading.Event()
        runs = runs_here.get()

        def says(at: datetime, line: str) -> None:
            if runs is None or not runs.cut_off:  # After a Ctrl-C no check has found anything.
                self._waiting.append(f'{at:%H:%M} Check {self._number} {line}')
                with contextlib.suppress(OSError, ValueError):  # Its reader may have gone.
                    while self._waiting and _takes_a_line():
                        print(self._waiting.pop(0), flush=True)
                told.set()

        timer = threading.Timer(
            _SHORT_S, says, (began, f'of the gym has begun, with --mode {self._mode}. {self._long}')
        )
        timer.daemon = True
        timer.start()
        ended, found = 'ended without a result', ''
        try:
            report = self._gate(*asked, **more)
            ended, found = _found(report)
            if report.passed or MUTANTS_CHECK in report.ran:  # It has tried everything.
                self._long = f'The last whole check took {_lasted(start)}.'
            return report
        finally:
            timer.cancel()
            timer.join()  # Its line comes before the next one.
            if told.is_set():
                says(datetime.now(), f'{ended} after {_lasted(start)}. {found}The build goes on.')
                self._number += 1


def _takes_a_line() -> bool:
    """Whether stdout takes a line now. A terminal that somebody has stopped, as Ctrl-S does, holds
    whoever writes to it, and here the agent would wait for its report."""
    try:
        return bool(select.select([], [sys.stdout], [], 0)[1])
    except (OSError, TypeError, ValueError):  # It is closed, or no file: nobody waits there.
        return True


def _found(report: QAReport) -> tuple[str, str]:
    """How a check with this *report* ended, and the first thing that did not hold."""
    if report.passed:
        return 'passed', ''
    first = next(check for check in report.checks if check.status == report.status)
    words = textwrap.shorten(printable(why(first)), _WIDTH, placeholder=' ...')
    return 'failed' if report.status == 'fail' else 'could not decide', f'{words} '


def _lasted(start: float) -> str:
    """The time since *start*, such as 10 min 19 s."""
    minutes, seconds = divmod(round(time.monotonic() - start), 60)
    return f'{minutes} min {seconds} s' if minutes else f'{seconds} s'
