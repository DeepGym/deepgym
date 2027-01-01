"""``deepgym register``: list gym folders in DeepGym under a benchmark, or take one out."""

from __future__ import annotations

import argparse
import shlex
from pathlib import Path

from deepgym.cli_running import tell
from deepgym.registry import (
    entry_fields,
    load_environment_dir,
    register_benchmark,
    unlisted_folders,
    unregister_environment,
)

DEFAULT_BENCHMARK = 'local'


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('folders', nargs='*', type=Path, help='Gym folders to register')
    parser.add_argument(
        '--as',
        dest='benchmark',
        default=DEFAULT_BENCHMARK,
        metavar='BENCHMARK',
        help=f'List each as BENCHMARK/<folder name> (default: {DEFAULT_BENCHMARK})',
    )
    parser.add_argument('--remove', metavar='ID', help='Take out the registered environment ID')


def run(args: argparse.Namespace) -> None:
    """Register every folder of *args* once each loads, or take ``--remove`` out.

    Raises:
        ValueError: With the loader's error for a folder that does not load, and for folder
            names :func:`~deepgym.registry.register_benchmark` refuses, before any is
            registered; and for an id nothing registered.
    """
    if bool(args.folders) == bool(args.remove):
        raise ValueError('Name the gym folders to register, or one id to --remove')
    if args.remove:
        unregister_environment(args.remove)
        print(f'Removed {args.remove}. Its folder is left as it is.')
        return
    # Resolved once, before anything reads or names them: `.` is the folder it stands for.
    folders = [folder.resolve() for folder in args.folders]
    fields = [entry_fields(load_environment_dir(folder)) for folder in folders]
    register_benchmark(args.benchmark, folders, fields, replace=False)
    for folder in folders:
        print(f'Registered {args.benchmark}/{folder.name}')
    tell(f'To see {"it" if len(folders) == 1 else "them"} in the DeepGym UI: deepgym console')
    if unlisted := unlisted_folders(args.benchmark):
        print(f'{args.benchmark} also links gyms that are not listed. To list them again:')
        print(shlex.join(['deepgym', 'register', '--as', args.benchmark, *map(str, unlisted)]))
