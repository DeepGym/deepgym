"""A failed case in words: the same for ``deepgym run`` and for the list of ``deepgym qa``."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence

from deepgym.models import CaseResult


def case_line(case: CaseResult, place: int, shown: Callable[[str], str]) -> str:
    """Name the failed *case*, by its *place* if it has no id, with its input and why it failed.
    *shown* writes each of these texts for a line, whole or not."""
    name = shown(case.id) or f'case {place}'
    return f'{name}{_given(case, shown)}: {_reason(case, shown)}'


def _given(case: CaseResult, shown: Callable[[str], str]) -> str:
    """The input of *case* in brackets, unless its error begins with it."""
    if not case.input_summary or (case.error or '').startswith(f'{case.input_summary}: '):
        return ''
    return f' ({shown(case.input_summary)})'


def _reason(case: CaseResult, shown: Callable[[str], str]) -> str:
    """Why *case* failed: its error, or what was expected and what the answer gave."""
    got = _value(case.actual_summary, shown) if case.actual_summary else 'nothing'
    if error := (case.error or '').strip():
        # Some graders say only what they expected, or cut a long reason before the answer.
        half = case.actual_summary and error.startswith('expected ') and ' got ' not in error
        return f'{shown(error)}, got {got}' if half else shown(error)
    if case.expected_summary:
        want, note = _value(case.expected_summary, shown), ''
        if want == got and case.expected_summary != case.actual_summary:
            want, got = shown(repr(case.expected_summary)), shown(repr(case.actual_summary))
            note = ' (they differ in what is left out here)' if want == got else ''
        return f'expected {want}, got {got}{note}'
    return got if case.actual_summary else 'the grader gives no reason'


def _value(text: str, shown: Callable[[str], str]) -> str:
    """*text* for a line, in quotes if blanks at its ends would not show."""
    return shown(text if text == text.strip() else repr(text))


def written_out(text: str) -> str:
    """*text* with what does not print as Python writes it, such as ``\\n``. So nothing in it moves
    the cursor, and two texts that differ do not look alike."""
    return ''.join(char if char.isprintable() else repr(char)[1:-1] for char in text)


def alike(said: Iterable[str]) -> list[list[str]]:
    """The errors in *said* in groups: those whose first lines differ only in words with a digit,
    such as an id or an exit code, are one."""
    groups: dict[str, list[str]] = {}
    for text in said:
        groups.setdefault(without_numbers(text.partition('\n')[0]), []).append(text)
    return list(groups.values())


def without_numbers(text: str) -> str:
    """The words of *text*, with a mark for each that has a digit, such as an id or a time."""
    return ' '.join('#' if re.search(r'\d', word) else word for word in text.split())


_NAMED = 5
"""How many names :func:`some` gives."""


def some(names: Sequence[str]) -> str:
    """The first of *names*, and how many more there are."""
    more = f' and {len(names) - _NAMED:,} more' if len(names) > _NAMED else ''
    return ', '.join(map(written_out, names[:_NAMED])) + more
