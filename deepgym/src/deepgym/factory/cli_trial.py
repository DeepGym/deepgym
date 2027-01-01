"""Try what a build starts, before it does: an agent's CLI, and a command in Codex's sandbox."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from deepgym.factory.builder_codex import codex_args, in_sandbox
from deepgym.factory.builder_reads import python_folders, readable_paths, unreadable_paths
from deepgym.qa.evidence import printable

_ERROR = re.compile(r'\w*error: ', re.IGNORECASE)


def tried(argv: Sequence[str], folder: Path, env: Mapping[str, str]) -> tuple[bool, str]:
    """Whether *argv* works in *folder* with *env* alone, and the last line it prints, or if it
    fails the first one that names an error: Node prints a stack and its own version after that.
    A program in Rust, as Codex is, ends with a note on how to see its stack: that is left out."""
    try:
        done = subprocess.run(
            argv, cwd=folder, env=env, stdin=subprocess.DEVNULL, capture_output=True, check=False
        )
    except OSError as exc:
        return False, str(exc)
    printed = (done.stderr + done.stdout).decode(errors='replace').split('\n')
    lines = [line for line in map(str.strip, printed) if line and not line.startswith('note: ')]
    works = done.returncode == 0
    wrong = [] if works else list(filter(_ERROR.match, lines))
    return works, printable((wrong or lines[-1:] or ['nothing'])[0]).rstrip('.')


def in_codex(
    binary: str, source: str, workspace: Path, home: Path, env: Mapping[str, str]
) -> Callable[..., tuple[bool, str]]:
    """What tries a command, as :func:`tried` does, in the sandbox that the Codex *binary* gives
    the commands of a build from *source*."""
    readable = readable_paths(workspace, home, source, None, binary, env)
    closed = unreadable_paths(home, binary)
    args = codex_args(source, home, (*readable, *python_folders()), closed)
    return lambda *command: tried([binary, *in_sandbox(args, workspace, *command)], workspace, env)
