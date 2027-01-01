"""``deepgym build``: let a coding agent write a gym from real history, and check it."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from deepgym.cli_output import goes_on_unread
from deepgym.sandboxes import PROVIDERS

if TYPE_CHECKING:
    from deepgym.factory.build_record import BuildRecord


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        'source', nargs='?', help='Local source file or directory, or an HTTP(S) source URL'
    )
    parser.add_argument(
        '--repair',
        type=Path,
        metavar='GYM',
        help='In place of a source: the folder of a gym whose verifier does not grade answers as '
        'you settled them with deepgym settle. The agent repairs it in a copy',
    )
    parser.add_argument(
        '--resume',
        type=Path,
        metavar='WORKSPACE',
        help='In place of a source: the workspace of a --headless build with Claude Code that '
        'ended without a gym, such as one that you stopped. The agent goes on there. Takes no '
        'other option but --image and --unsafe-local-qa: the rest stays as it was',
    )
    parser.add_argument(
        '--agent',
        metavar='{claude,codex}',  # The builder checks the name, to say why it refuses one.
        help='Installed coding CLI to launch: Claude Code, or Codex with --headless',
    )
    parser.add_argument(
        '--headless',
        action='store_true',
        help='Leave the build alone: the agent asks nothing and the gate starts by itself',
    )
    parser.add_argument(
        '--unsafe-local-qa',
        action='store_true',
        help='Allow a --mode local build to execute agent-authored code as your host user',
    )
    parser.add_argument('--out', type=Path, help='New workspace outside the source directory')
    parser.add_argument(
        '--request',
        metavar='FILE_OR_TEXT',
        help='The request that the gym is about, such as the text of an issue: a file that holds '
        'its words, or the words themselves',
    )
    parser.add_argument(
        '--mode',
        choices=['local', 'daytona', *PROVIDERS],
        help='QA backend (default: docker). local runs the authored verifier on this machine.',
    )
    parser.add_argument(
        '--image',
        metavar='NAME',
        help='The image that the gym runs in, with the packages that its code needs: one that '
        'docker or apple can start, a registry image for modal and daytona, a template id for '
        'e2b. The build tries it first and writes it into the gym (default for docker and apple: '
        'DEEPGYM_CONTAINER_IMAGE)',
    )


@goes_on_unread()
def run(args: argparse.Namespace) -> None:
    """Run the build, then say its verdict, why, and what to do next.

    Exits with the build's code: 0 when the gate passed, 1 when it failed the gym, and else 2.
    """
    from deepgym import cli_repair
    from deepgym.error_text import error_text
    from deepgym.factory.build_ending import ending
    from deepgym.factory.build_record import AgentStoppedError, NoGymError, error_exit_code
    from deepgym.factory.builder import build
    from deepgym.factory.builder_gate import GateNotRunError

    try:
        if args.resume is not None:
            record = _resume(args)
        elif args.agent is None:
            raise ValueError('Give --agent claude or --agent codex')
        elif args.repair is not None:
            record = cli_repair.run(args)
        elif args.source is None:
            raise ValueError('Give a source, or a gym with --repair')
        else:
            record = build(
                args.source,
                args.agent,
                args.out,
                headless=args.headless,
                mode=args.mode or 'docker',
                unsafe_local_qa=args.unsafe_local_qa,
                request=args.request,
                image=args.image,
            )
    except (NoGymError, GateNotRunError) as exc:
        failed = '' if isinstance(exc, AgentStoppedError) else 'Error: '
        print(f'{failed}{error_text(exc)}\n{exc.following}', file=sys.stderr)
        sys.exit(error_exit_code(exc))
    print(f'\n{ending(record)}')
    if record.exit_code:
        sys.exit(record.exit_code)


def _resume(args: argparse.Namespace) -> BuildRecord:
    """Let the build go on that *args* name."""
    from deepgym.factory.builder_resume import resume

    own = ('source', 'repair', 'agent', 'headless', 'out', 'request', 'mode')
    if given := [name for name in own if getattr(args, name) not in (None, False)]:
        named = ', '.join('the source' if name == 'source' else f'--{name}' for name in given)
        raise ValueError(f'--resume goes on with a build as it was asked for: leave out {named}')
    return resume(args.resume, unsafe_local_qa=args.unsafe_local_qa, image=args.image)
