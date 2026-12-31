"""``deepgym compare A B``: say whether B solves more than A, or whether that may be chance."""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Iterator, Sequence, Set
from pathlib import Path
from typing import TYPE_CHECKING

from deepgym.screen_table import CUT_OFF

if TYPE_CHECKING:
    from deepgym.compare import Attempt, CompareReport, SideSummary, TaskComparison, TaskSide
    from deepgym.compare_files import Side

CHANCE = 0.05
"""From this p-value on, a difference may be chance: the usual bound."""
FEW_TASKS = 2
"""So few tasks say nothing of any others."""

_LEFT_OUT = {
    'changed': 'not the same in A and B, since the gym or the rule for a pass changed',
    'ambiguous': 'more than one version of the gym in A or in B',
    'uncomparable': 'no verdict in A or none in B',
    'only_a': 'only in A',
    'only_b': 'only in B',
}
"""Why the tasks in each of these fields of a report are not compared."""


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('a', type=Path, metavar='A', help='One run, such as the older model')
    parser.add_argument('b', type=Path, metavar='B', help='The run to compare with it')
    parser.add_argument('--json', action='store_true', help='Print the whole report as JSON')


def run(args: argparse.Namespace) -> None:
    """Print the comparison. Exits 2 if no task could be compared."""
    from deepgym.compare import compare
    from deepgym.compare_files import read_side, with_any_difficulty, with_names_of

    a, b = read_side(args.a), read_side(args.b)
    one, other, reworded, unknown = with_any_difficulty(a.attempts, b.attempts)
    other = with_names_of(one, other)
    report = compare(one, other)
    if args.json:
        print(report.model_dump_json(indent=2))
    else:
        print(*_lines(report, (a, b), (args.a, args.b)), sep='\n')
        compared = {task.key for task in report.tasks if task.status == 'compared'}
        if cut := [*_cut_off('A', one, compared), *_cut_off('B', other, compared)]:
            print(f'{CUT_OFF}: {", ".join(cut)}')
        if names := ', '.join(name for name in reworded if name in compared):
            print(f'Compared all the same, as only the difficulty was changed in between: {names}')
        if gone := [task for task in (*report.changed, *report.ambiguous) if task in unknown]:
            print(
                f'Not here as it was in either run: {", ".join(gone)}. If only the difficulty was '
                'changed in between, DeepGym can tell once the gym is as it was in one of them: '
                'put that version back, or compare them on a machine that has it.'
            )
    if not report.compared:
        sys.exit(2)


def _lines(
    report: CompareReport, sides: tuple[Side, Side], paths: tuple[Path, Path]
) -> Iterator[str]:
    compared = [row for row in report.tasks if row.status == 'compared']
    a, b = [', '.join(side.models) for side in sides]
    apart = len(sides[0].models) == len(sides[1].models) == 1 and a != b
    called = (a, b) if apart else ('A', 'B')
    if compared:
        yield _headline(report, compared, *called)
    else:
        yield 'Nothing was compared: no task has a verdict on both sides for the same gym.'
    yield ''
    width = max(len(a), len(b))
    yield f'A  {a:{width}}  {_numbers(report.a, [row.a for row in compared])}  ({paths[0]})'
    yield f'B  {b:{width}}  {_numbers(report.b, [row.b for row in compared])}  ({paths[1]})'
    one, other = (side.setup for side in sides)
    if differs := [what for what in one if one[what] != other[what]]:
        said = [f'{what} ({", ".join(one[what])} and {", ".join(other[what])})' for what in differs]
        yield f'Not run alike, which can make a difference too: {", ".join(said)}'
    for field, why in _LEFT_OUT.items():
        if tasks := getattr(report, field):
            yield f'Left out, {why}: {", ".join(tasks)}'
    for letter, side in ('A', report.a), ('B', report.b):
        if side.no_verdict:
            lacking = ', '.join(f'{count} {reason}' for reason, count in side.no_verdict.items())
            yield f'Left out, attempts without a verdict in {letter}: {lacking}'
    if compared:
        yield ''
        yield from _answers(report, *called)


def _cut_off(letter: str, side: Sequence[Attempt], compared: Set[str]) -> Iterator[str]:
    """How many attempts of a *side* at the *compared* tasks a limit cut off, if there is one."""
    judged = [attempt for attempt in side if attempt.key in compared and attempt.has_verdict]
    if cut := sum(attempt.truncated and not attempt.solved for attempt in judged):
        yield f'{cut} of {len(judged)} attempts in {letter}'


def _numbers(side: SideSummary, tasks: Sequence[TaskSide]) -> str:
    """The pass rate of a *side*, an average over the compared *tasks*, and their attempts."""
    attempts = sum(task.attempts for task in tasks) if tasks else side.attempts
    rate = f'pass rate {side.passk.pass_at_k[1]:.1%}, ' if side.passk else ''
    return f'{rate}{attempts} attempt{"" if attempts == 1 else "s"}'


def _headline(report: CompareReport, tasks: Sequence[TaskComparison], a: str, b: str) -> str:
    """What to pass on: who solved more, and what that tells of these tasks and of others."""
    gain, lean, where = report.gains[1].mean, _lean(tasks), _these(len(tasks))
    chance = report.significance.p_value >= CHANCE
    of_a, of_b, unit = _solved(report, tasks)
    too_few = f'{"one task is" if len(tasks) == 1 else f"{len(tasks)} tasks are"} too few to say'
    if not chance and gain * lean <= 0:
        return (
            f'On {where}, {b if lean > 0 else a} is ahead if each attempt counts the same, but not '
            'if each task does, so neither is clearly better.'
        )
    if _level(gain):
        others = 'each' if of_a == of_b else f'and {of_b}'
        said = f'{a} and {b} did equally well on {where} ({of_a}{unit} {others})'
        return (
            f'{said}, but {too_few} the same of others.' if len(tasks) <= FEW_TASKS else f'{said}.'
        )
    said = (
        f'{b} solved more than {a} on {where} ({of_b}{unit} against {of_a})'
        if gain > 0
        else f'{a} solved more than {b} on {where} ({of_a}{unit} against {of_b})'
    )
    if chance:
        others = f', and {too_few} anything of others' if len(tasks) <= FEW_TASKS else ''
        return f'{said}, but that may be chance{others}.'
    if _worst_and_best(report)[0] < 0:
        return f"{said}. That's unlikely to be chance, but {too_few} the same of others."
    return f"{said}, and that's unlikely to be chance."


def _lean(tasks: Sequence[TaskComparison]) -> float:
    """Above 0 if the test sees B ahead. It weighs a task by its attempts and the pass rate does
    not, so if these differ much from task to task, the two can point to different sides."""
    return sum(
        row.delta * row.a.attempts * row.b.attempts / (row.a.attempts + row.b.attempts)
        for row in tasks
    )


def _solved(report: CompareReport, tasks: Sequence[TaskComparison]) -> tuple[str, str, str]:
    """What A and B solved, `7 of 8` with ` attempts` if these are more than the tasks. It is the
    pass rate if one had more attempts at some tasks than at others: that is an average over the
    tasks, and would not fit the counts."""
    sides = [[row.a for row in tasks], [row.b for row in tasks]]
    if any(len({task.attempts for task in side}) > 1 for side in sides):
        return *(f'{side.passk.pass_at_k[1]:.1%}' for side in (report.a, report.b)), ''
    counts = [(sum(t.solved for t in side), sum(t.attempts for t in side)) for side in sides]
    unit = '' if all(attempts == len(tasks) for _, attempts in counts) else ' attempts'
    return *(f'{solved} of {attempts}' for solved, attempts in counts), unit


def _answers(report: CompareReport, a: str, b: str) -> Iterator[str]:
    """The numbers, each below the question that it answers."""
    p, gain = report.significance.p_value, report.gains[1].mean
    if not _level(gain) or p < 1:  # else there is no difference to explain
        times = 'fewer than 1' if p < 0.01 else f'{p * 100:.0f}'
        yield 'Could that be chance?'
        yield (
            f'  {"It may" if p >= CHANCE else "Unlikely"}. Two equally good models would differ at '
            f'least this much in {times} of 100 such comparisons (p = {p:.3g}).'
        )
    worst, best = _worst_and_best(report)
    ahead = a if gain < 0 else b
    here = '' if _level(gain) else f' Here it is {abs(gain) * 100:.1f} points better.'
    yield 'What about other tasks like these?'
    if worst < 0:
        yield (
            f'  Not certain. Over all such tasks, {ahead} can be anything from {-worst * 100:.1f} '
            f'points worse to {best * 100:.1f} points better on average (95% interval).{here}'
        )
    else:
        sure = 'Not certain' if p >= CHANCE else 'Likely better there too'
        yield (
            f'  {sure}. Over all such tasks, {ahead} is {worst * 100:.1f} to {best * 100:.1f} '
            f'points better on average (95% interval).{here}'
        )
    yield 'Tasks are paired by their name, or by their content if only the name differs.'


def _worst_and_best(report: CompareReport) -> tuple[float, float]:
    """The ends of the interval, as seen by the side that solved more here."""
    gain = report.gains[1]
    return (gain.low, gain.high) if gain.mean >= 0 else (-gain.high, -gain.low)


def _level(gain: float) -> bool:
    return math.isclose(gain, 0, abs_tol=1e-9)


def _these(tasks: int) -> str:
    return 'this task' if tasks == 1 else f'these {tasks} tasks'
