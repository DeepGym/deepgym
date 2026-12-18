"""``deepgym harbor grade``: grade patch files on one build of a Harbor task."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from deepgym.harbor.environment import HarborEnvironment
from deepgym.harbor.grade_gym import Cleanup, GradeGym
from deepgym.harbor.patch_grade import PatchGrade, grade_patches

_APPLIED = {True: 'yes', False: 'no', None: '-'}


def run(args: argparse.Namespace) -> None:
    """Grade each ``--patch`` and print the grades, then the ids of the sandboxes and
    templates deleted and of the templates kept, which an error or Ctrl-C prints too. Exit 1
    unless every patch got a verdict and everything was deleted."""
    if args.concurrency < 1:
        print('Error: --concurrency must be >= 1', file=sys.stderr)
        sys.exit(1)
    diffs = [(name, Path(name).read_bytes()) for name in args.patch]
    folder = Path(args.task)
    env = HarborEnvironment.from_dir(folder)
    notices = sys.stderr if args.json else sys.stdout  # --json keeps stdout pure JSON
    print(f'Using the folder {folder.resolve()}', file=notices)
    gym = GradeGym(args.mode)
    grades: list[PatchGrade] | None = None
    try:
        grades = grade_patches(env, diffs, gym, args.concurrency)
    finally:
        cleanup = gym.clean_up()
        if grades is None:
            print(*_cleanup_lines(cleanup), sep='\n', file=sys.stderr)
    if args.json:
        patches = [grade.model_dump(mode='json') for grade in grades]
        print(json.dumps({'task': env.name, 'patches': patches, **cleanup.model_dump()}, indent=2))
    else:
        _print_text(grades, cleanup)
    if cleanup.not_deleted or any(grade.verdict != 'scored' for grade in grades):
        sys.exit(1)


def _print_text(grades: list[PatchGrade], cleanup: Cleanup) -> None:
    """Each patch's stderr, as ``deepgym run`` prints a run's, then the table, then what
    was deleted and kept: the summary comes last."""
    from deepgym.cli import _indent

    for grade in grades:
        if grade.stderr:
            print(f'\n  Stderr of {grade.patch}:\n{_indent(grade.stderr)}')
    print('', _table(grades), *_cleanup_lines(cleanup), sep='\n')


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
    verdict = grade.verdict
    if verdict == 'no verdict':
        verdict += f' ({grade.error_type or "verifier_error"})'
    reward = '-' if grade.reward is None else f'{grade.reward:.4f}'
    said = grade.reason if grade.verdict == 'not graded' else grade.details
    first_line = (said or '').strip().partition('\n')[0]
    return grade.patch, _APPLIED[grade.applied], reward, verdict, first_line


def _aligned(row: tuple[str, ...], widths: list[int]) -> str:
    """The row's cells padded to *widths*, its last one as it is."""
    cells = [cell.ljust(width) for cell, width in zip(row, widths)]
    return '  '.join([*cells, row[-1]]).rstrip()


def _cleanup_lines(cleanup: Cleanup) -> list[str]:
    lines = [
        f'\nDeleted sandboxes: {", ".join(cleanup.deleted_sandboxes) or "none"}',
        f'Deleted templates: {", ".join(cleanup.deleted_templates) or "none"}',
    ]
    if cleanup.kept_templates:
        kept = ', '.join(cleanup.kept_templates)
        lines.append(f'Kept templates (ready before, other runs may use them): {kept}')
    if cleanup.not_deleted:
        lines.append(f'Not deleted (delete them in E2B): {", ".join(cleanup.not_deleted)}')
    return lines
