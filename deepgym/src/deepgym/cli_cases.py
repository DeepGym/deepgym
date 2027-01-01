"""The cases that failed a run, one line each, as ``deepgym run`` prints them."""

from __future__ import annotations

from deepgym.case_text import case_line, written_out
from deepgym.models import RunResult

_SHOWN = 20
"""How many are printed. ``--json`` has every one."""
_START, _END = 300, 100
"""How many characters of a longer text are printed. The templates end a reason at 300, so theirs
stay whole, and a crash names its error at the end."""


def failed_cases(result: RunResult) -> str:
    """The lines on what failed *result*, or '' if there is nothing to say.

    With full marks no check counted against the run, and without a verdict its cases show
    nothing, so neither has any.
    """
    cases = result.cases or []
    failed = [
        f'    {case_line(case, place, on_one_line)}'
        for place, case in enumerate(cases, 1)
        if not case.passed
    ]
    if not failed or not result.has_verdict or (result.passed and result.score == 1):
        return ''
    more = [f'    ... and {len(failed) - _SHOWN} more'] if len(failed) > _SHOWN else []
    head = f'  Failed cases, {len(failed)} of {len(cases)} (in full with --json):'
    return '\n'.join([head, *failed[:_SHOWN], *more])


def on_one_line(text: str) -> str:
    """*text* on one line, and of a long one the start and the end."""
    line = written_out(text)
    if (left_out := len(line) - _START - _END) <= 0:
        return line
    return f'{line[:_START]} [... {left_out} characters ...] {line[-_END:]}'
