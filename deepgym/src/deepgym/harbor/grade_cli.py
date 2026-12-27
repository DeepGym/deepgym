"""``deepgym harbor grade``: grade patch files on one build of a Harbor task."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from deepgym.harbor.environment import HarborEnvironment
from deepgym.harbor.grade_gym import Cleanup, GradeGym
from deepgym.harbor.patch_grade import PatchGrade, grade_patches
from deepgym.registry import harbor_tasks_in

_APPLIED = {True: 'yes', False: 'no', None: '-'}


def run(args: argparse.Namespace) -> None:
    """Grade the ``--reference``, then each ``--patch``, and print the grades, then the ids of the
    sandboxes and templates deleted and of the templates kept, which an error or Ctrl-C prints
    too. Exit 1 unless every patch got a verdict, the reference full marks, and everything was
    deleted."""
    if args.concurrency < 1:
        print('Error: --concurrency must be >= 1', file=sys.stderr)
        sys.exit(1)
    if '' in (args.reference, *args.patch):  # a shell variable that is not set
        print('Error: the name of a patch file is empty', file=sys.stderr)
        sys.exit(2)
    if not args.patch and not args.reference:
        print('Error: give a --patch, or the right one as --reference', file=sys.stderr)
        sys.exit(2)
    right = [args.reference] if args.reference else []
    diffs = [(name, Path(name).read_bytes()) for name in (*right, *args.patch)]
    reference = diffs.pop(0) if right else None
    folder = Path(args.task)
    if not (folder / 'task.toml').is_file() and (tasks := harbor_tasks_in(folder, by_name=False)):
        raise ValueError(f'{folder} is no Harbor task{tasks}')
    env = HarborEnvironment.from_dir(folder)
    notices = sys.stderr if args.json else sys.stdout  # --json keeps stdout pure JSON
    print(f'Using the folder {folder.resolve()}', file=notices)
    gym = GradeGym(args.mode)
    grades, cleanup = gym.run_then_clean_up(
        lambda: grade_patches(env, diffs, gym, args.concurrency, reference)
    )
    if args.json:
        patches = [grade.model_dump(mode='json') for grade in grades]
        print(json.dumps({'task': env.name, 'patches': patches, **cleanup.model_dump()}, indent=2))
    else:
        _print_text(grades, cleanup)
    if cleanup.not_deleted or _stopped(grades[0]) or any(g.verdict != 'scored' for g in grades):
        sys.exit(1)


def _stopped(first: PatchGrade) -> str | None:
    """Why no patch after the *first* was graded: it is a reference below full marks. Else None."""
    if not first.reference or first.full_marks:
        return None
    if first.verdict == 'no verdict':
        why = 'got no verdict, so nothing shows whether the tests work. Run the command again'
    elif first.verdict == 'not graded':
        why = f'was not applied: {first.reason}'
    else:
        why = 'did not score 1, so the tests or the reference is broken'
        if first.stderr.strip():
            why += '. What the tests printed for it stands above'
    return f'\nThe reference {why}. No other patch is graded before it scores 1.\n'


def _print_text(grades: list[PatchGrade], cleanup: Cleanup) -> None:
    """Each patch's stderr, as ``deepgym run`` prints a run's, then the table, then what
    was deleted and kept: the summary comes last."""
    from deepgym.cli import _indent

    for grade in grades:
        if grade.stderr:
            print(f'\n  Stderr of {grade.patch}:\n{_indent(grade.stderr)}')
    print('', _table(grades), *filter(None, [_stopped(grades[0])]), *cleanup.lines(), sep='\n')


def _table(grades: list[PatchGrade]) -> str:
    """One row per patch, with its reward components on a line of their own below it."""
    header = ('PATCH', 'APPLIED', 'REWARD', 'VERDICT', 'DETAILS')
    rows = [_row(grade) for grade in grades]
    widths = [max(len(row[column]) for row in [header, *rows]) for column in range(4)]
    lines = [_aligned(header, widths)]
    for row, grade in zip(rows, grades):
        lines.append(_aligned(row, widths))
        if grade.reward_components:
            parts = (f'{name}={value:g}' for name, value in grade.reward_components.items())
            lines.append(' ' * (widths[0] + 2) + 'components: ' + ', '.join(parts))
    return '\n'.join(lines)


def _row(grade: PatchGrade) -> tuple[str, str, str, str, str]:
    verdict = 'wrote no reward' if grade.reward_written is False else grade.verdict
    if verdict == 'no verdict':
        verdict += f' ({grade.error_type or "verifier_error"})'
    reward = '-' if grade.reward is None else f'{grade.reward:.4f}'
    said = grade.reason if grade.verdict == 'not graded' else grade.details
    first_line = (said or '').strip().partition('\n')[0]
    name = f'{grade.patch} (reference)' if grade.reference else grade.patch
    return name, _APPLIED[grade.applied], reward, verdict, first_line


def _aligned(row: tuple[str, ...], widths: list[int]) -> str:
    """The row's cells padded to *widths*, its last one as it is."""
    cells = [cell.ljust(width) for cell, width in zip(row, widths)]
    return '  '.join([*cells, row[-1]]).rstrip()
