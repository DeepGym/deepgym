"""``deepgym new``: write a gym folder from the example, or around files of a Git repository."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import TYPE_CHECKING

from deepgym.factory.scaffold import KINDS, scaffold, write_repo_files

if TYPE_CHECKING:
    from deepgym.factory.source_files import CommitFiles

IN_A_BUILD = (
    'In a build (DEEPGYM_BUILD_CHANNEL is set), use deepgym qa envs/NAME --mode MODE. It runs '
    'every check. To try one answer, use deepgym run envs/NAME --solution FILE.'
)
"""What a build's agent is told: only the builder outside its sandbox can grade a gym. It names the
variable for a person who has it in a shell of their own."""
_LEFT_OUT = (
    "\nThe example's own code and controls are left out. Rewrite each file for your task, and add "
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('name', help='Environment name, lowercase snake_case')
    parser.add_argument(
        '--kind',
        required=True,
        choices=KINDS,
        help='function: call a function; script: run a stdin/stdout script; repo-patch: '
        'apply a diff to fixture files; multi-turn: score an agent episode',
    )
    parser.add_argument('--dir', default='.', help='Parent directory (default: current directory)')
    parser.add_argument(
        '--from',
        dest='revision',
        metavar='COMMIT',
        help='With --files: the commit to copy them from, such as "FIX^" for the one before a fix',
    )
    parser.add_argument(
        '--files',
        nargs='+',
        metavar='PATH',
        help='For --kind repo-patch: copy these files and folders of a Git repository to '
        'NAME/repo/, byte for byte. Paths start at the top of the repository. If NAME is there, '
        'only the files are added',
    )
    parser.add_argument(
        '--repo',
        type=Path,
        metavar='DIR',
        help='The Git repository of --files (default: the one of the current directory, or in a '
        "build the copy of the source's history)",
    )


def run(args: argparse.Namespace) -> None:
    """Write the folder that *args* ask for, or add files of a repository to it.

    Raises:
        ValueError: If one of --from and --files is there alone, or --files with another kind; or
            with the reason why the folder or the files cannot be had. Nothing is written then.
    """
    from deepgym.factory.approval import folder_argument
    from deepgym.factory.builder_git import HISTORY_ENV
    from deepgym.factory.source_files import commit_files

    if bool(args.revision) != bool(args.files):
        raise ValueError('--from COMMIT and --files PATH ... go together')
    if args.files and args.kind != 'repo-patch':
        raise ValueError('--files needs --kind repo-patch')
    in_a_build = bool(os.environ.get('DEEPGYM_BUILD_CHANNEL'))
    gym = Path(args.dir, args.name)
    copied = None
    if args.files:
        repo = args.repo or Path(os.environ.get(HISTORY_ENV) or '.')
        copied = commit_files(repo, args.revision, args.files)
        if (gym / 'verifier.py').is_file():
            replaced = write_repo_files(gym, copied.files)
            print(f'{gym} is there already, so only files under its repo/ were written.')
            _print_copied(gym, copied)
            if replaced:
                print(f'Replaced, as another text was there: {", ".join(replaced)}')
            print('List the ones that are new in REPO_FILES in verifier.py.')
            return
    scaffold(
        args.name,
        args.kind,
        gym.parent,
        example=not in_a_build,  # Not every agent may delete what its gym has no use for.
        repo_files=copied and copied.files,
    )
    print(f'Created {gym} from the to_cents example (--kind {args.kind}):')
    written = {path.relative_to(gym).as_posix() for path in gym.rglob('*') if path.is_file()}
    for file in sorted(written - {f'repo/{name}' for name in (copied.files if copied else ())}):
        print(f'  {file}')
    if copied:
        _print_copied(gym, copied)
    checks = (
        f'  deepgym check {folder_argument(gym)}\n  deepgym qa {folder_argument(gym)} --mutants'
    )
    if in_a_build:
        needed = 'the controls/' if copied else 'the code and the controls/'
        print(f'{_LEFT_OUT}{needed} that it needs.\n{IN_A_BUILD}')
    elif copied:
        print(f'{_LEFT_OUT}the controls/ that it needs, then run:\n{checks}')
    else:
        print(
            '\nIt is a working example. Rewrite task.md, the reference, expected() in '
            'verifier.py, variants.py and any controls/ for your task, then run:\n' + checks
        )


def _print_copied(gym: Path, copied: CommitFiles) -> None:
    print(f'Copied to {gym}/repo/ from commit {copied.commit[:12]}, byte for byte:')
    for file in copied.files:
        print(f'  {file}')
    if copied.left_out:
        print(f'Left out, as links, no text or in Git LFS: {", ".join(copied.left_out)}')
