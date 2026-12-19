"""``deepgym list``: print the registered names, the bundled starter examples only on request."""

from __future__ import annotations

import argparse

from deepgym.registry import entry_label, is_example, list_environments


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        '--examples', action='store_true', help='Also list the bundled starter examples'
    )


def run(args: argparse.Namespace) -> None:
    """Print the registered names accepted by deepgym qa, one per line; the starter examples
    only with ``--examples``."""
    for entry in list_environments():
        if args.examples or not is_example(entry):
            print(entry_label(entry))
