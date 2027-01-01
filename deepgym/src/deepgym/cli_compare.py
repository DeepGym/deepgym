"""``deepgym compare A B``: say whether B solves more than A, or whether that may be chance."""

from __future__ import annotations

import argparse
import math
import shlex
import sys
from collections.abc import Iterator, Sequence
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
_SECOND = 'OTHER.jsonl'
"""What a screen calls the report of the next model, to be compared with its own."""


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
        compared = {task.key for task in report.tasks if task.status == 'compared'}
        judged = [
            [attempt for attempt in side if attempt.key in compared and attempt.has_verdict]
            for side in (one, other)
        ]
        some = any(
            attempt.solved or attempt.score or not attempt.truncated
            for side in judged
            for attempt in side
        )
        print(*_lines(report, (a, b), (args.a, args.b), some), sep='\n')
        if cut := [*_cut_off('A', judged[0]), *_cut_off('B', judged[1])]:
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


def how_to_compare(report: Path, rows: Sequence[dict]) -> str:
    """Say how to set another model beside the one whose screen wrote *report*, or that it made too
    few attempts at its tasks *rows* for that. The screen of that other model only says how the two
    are compared, which tells whether both together are too few."""
    # Whoever did as the first one's screen says has named it so. Some disks ignore letter case.
    if report.name.casefold() == _SECOND.casefold():
        compare = shlex.join(['deepgym', 'compare', 'FIRST.jsonl', str(report)])
        return f'To compare it with the first one: {compare}'
    verdicts = [row['valid'] for row in rows if row['valid']]
    if fewest := _too_few([(count, count) for count in verdicts]):
        needed = f'screen both with --attempts {fewest} or more'
        if any(row['no_verdict'] for row in rows):  # The attempts may have been enough.
            each = ' at each task' if len(verdicts) > 1 else ''
            needed = f'both need at least {fewest} attempts with a verdict{each}'
        few = 'with so few as here, any difference may be chance'
        return f'To compare another model, {needed}: {few}.'
    compare = shlex.join(['deepgym', 'compare', str(report), _SECOND])
    return (
        f'To compare another model, run the same command with it and --out {_SECOND}. '
        f'Then: {compare}'
    )


def _too_few(attempts: Sequence[tuple[int, int]]) -> int | None:
    """How many attempts each side needs at each task at least, if the *attempts* of both, a pair
    for each task, are too few for any other answer than that a difference may be chance."""
    from deepgym.compare import fewest_attempts, surest_p_value

    return fewest_attempts(len(attempts), CHANCE) if surest_p_value(attempts) >= CHANCE else None


def _lines(
    report: CompareReport, sides: tuple[Side, Side], paths: tuple[Path, Path], some: bool
) -> Iterator[str]:
    """The report in words. Without *some* attempt that was finished, or got a score all the same,
    it says nothing of the two models."""
    compared = [row for row in report.tasks if row.status == 'compared']
    one, other = (side.setup for side in sides)
    differs = [what for what in one if one[what] and other[what] and one[what] != other[what]]
    # A model's highest level has the name max with a login of Claude Code, whatever else it is.
    renamed = 'claude-code' in one['agent'] + other['agent'] or sides[0].models != sides[1].models
    if renamed and all(side.highest for side in sides):
        differs = [what for what in differs if what != 'effort']  # Each ran at its best.
    a, b = [_called(side, 'effort' in differs) for side in sides]
    apart = len(sides[0].models) == len(sides[1].models) == 1 and a != b
    called = (a, b) if apart else ('A', 'B')
    if not compared:
        yield 'Nothing was compared: no task has a verdict on both sides for the same gym.'
    elif some:
        yield _headline(report, compared, *called)
    else:
        two = f"{called[0]} and {called[1]} can't be told apart on {_these(len(compared))}"
        yield f'{two}: a limit cut off each attempt.'
    yield ''
    width = max(len(a), len(b))
    yield f'A  {a:{width}}  {_numbers(report.a, [row.a for row in compared])}  ({paths[0]})'
    yield f'B  {b:{width}}  {_numbers(report.b, [row.b for row in compared])}  ({paths[1]})'
    if differs:
        said = [f'{what} ({", ".join(one[what])} and {", ".join(other[what])})' for what in differs]
        yield f'Not run alike, which can make a difference too: {", ".join(said)}'
    for field, why in _LEFT_OUT.items():
        if tasks := getattr(report, field):
            yield f'Left out, {why}: {", ".join(tasks)}'
    for letter, side in ('A', report.a), ('B', report.b):
        if side.no_verdict:
            lacking = ', '.join(f'{count} {reason}' for reason, count in side.no_verdict.items())
            yield f'Left out, attempts without a verdict in {letter}: {lacking}'
    if compared and some:
        yield ''
        yield from _answers(report, *called)


def _called(side: Side, by_level: bool) -> str:
    """The models of a *side*, with the level of effort that they were asked for if *by_level*, and
    if they have any."""
    from deepgym.compare_files import NO_LEVELS

    efforts = side.setup['effort']
    level = f' at effort {", ".join(efforts)}' if by_level and efforts != (NO_LEVELS,) else ''
    return f'{", ".join(side.models)}{level}'


def _cut_off(letter: str, judged: Sequence[Attempt]) -> Iterator[str]:
    """How many of a side's *judged* attempts a limit cut off, if there is one."""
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
            f'least this much in {times} of 100 such comparisons (p = {p:.3g}).{_for_more(report)}'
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


def _for_more(report: CompareReport) -> str:
    """The advice to take more attempts, if no result of so few could be surer, else nothing."""
    made = [(row.a.attempts, row.b.attempts) for row in report.tasks if row.status == 'compared']
    if not (fewest := _too_few(made)):
        return ''
    each = '' if len(made) == 1 else ' at each task'
    return (
        ' With so few attempts the answer is always "It may": take at least '
        f'{fewest} with each model{each}.'
    )


def _worst_and_best(report: CompareReport) -> tuple[float, float]:
    """The ends of the interval, as seen by the side that solved more here."""
    gain = report.gains[1]
    return (gain.low, gain.high) if gain.mean >= 0 else (-gain.high, -gain.low)


def _level(gain: float) -> bool:
    return math.isclose(gain, 0, abs_tol=1e-9)


def _these(tasks: int) -> str:
    return 'this task' if tasks == 1 else f'these {tasks} tasks'
