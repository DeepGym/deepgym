"""The cases that failed a run, one line each, as ``deepgym run`` prints them."""

from __future__ import annotations

from deepgym.models import CaseResult, RunResult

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
        f'    {_line(case.id) or f"case {place}"}{_given(case)}: {_reason(case)}'
        for place, case in enumerate(cases, 1)
        if not case.passed
    ]
    if not failed or not result.has_verdict or (result.passed and result.score == 1):
        return ''
    more = [f'    ... and {len(failed) - _SHOWN} more'] if len(failed) > _SHOWN else []
    head = f'  Failed cases, {len(failed)} of {len(cases)} (in full with --json):'
    return '\n'.join([head, *failed[:_SHOWN], *more])


def _given(case: CaseResult) -> str:
    """The input of *case* in brackets, unless its error begins with it."""
    if not case.input_summary or (case.error or '').startswith(f'{case.input_summary}: '):
        return ''
    return f' ({_line(case.input_summary)})'


def _reason(case: CaseResult) -> str:
    """Why *case* failed: its error, or what was expected and what the answer gave."""
    got = _value(case.actual_summary) if case.actual_summary else 'nothing'
    if error := (case.error or '').strip():
        # Some graders say only what they expected, or cut a long reason before the answer.
        half = case.actual_summary and error.startswith('expected ') and ' got ' not in error
        return f'{_line(error)}, got {got}' if half else _line(error)
    if case.expected_summary:
        want, note = _value(case.expected_summary), ''
        if want == got and case.expected_summary != case.actual_summary:
            want, got = _line(repr(case.expected_summary)), _line(repr(case.actual_summary))
            note = ' (they differ in what is left out here)' if want == got else ''
        return f'expected {want}, got {got}{note}'
    return got if case.actual_summary else 'the grader gives no reason'


def _value(text: str) -> str:
    """*text* for a line, in quotes if blanks at its ends would not show."""
    return _line(text if text == text.strip() else repr(text))


def _line(text: str) -> str:
    """*text* on one line, and of a long one the start and the end."""
    line = written_out(text)
    if (left_out := len(line) - _START - _END) <= 0:
        return line
    return f'{line[:_START]} [... {left_out} characters ...] {line[-_END:]}'


def written_out(text: str) -> str:
    """*text* with what does not print as Python writes it, such as ``\\n``. So nothing in it moves
    the cursor, and two texts that differ do not look alike."""
    return ''.join(char if char.isprintable() else repr(char)[1:-1] for char in text)
