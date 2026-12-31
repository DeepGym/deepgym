"""The rules that say what Claude Code's own file tools read and edit in a build."""

from __future__ import annotations

import re
import sys
import unicodedata
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Literal

from deepgym.factory.builder_source import AgentRefusedError, check_rule
from deepgym.folder_links import within

# Claude Code reads a Read rule as a pattern (seen with Claude Code 2.1.346). A backslash makes
# [, ] or * match itself, and a backslash is written as four, as the rule's text turns two into
# one first. No form matched a ? alone.
_PATTERN = re.compile(r'([\[\]*])')


def path_rule(tool: Literal['Read', 'Edit'], path: str) -> str:
    """The rule that lets the file tools read or edit the file or folder *path* unasked. Two
    leading slashes mark an absolute path."""
    named = _named(path)
    return f'{tool}(/{named}/**)' if Path(path).is_dir() else f'{tool}(/{named})'


def rule_alone(tool: Literal['Read', 'Edit'], folder: Path) -> list[str]:
    """The rule for *folder*, or none for a folder no rule can name alone: with a ? in its path the
    file tools would read a folder beside it too, for what they may edit they may read."""
    try:
        check_rule(str(folder))
    except AgentRefusedError:
        return []
    return [] if _has_twin(folder) else [path_rule(tool, str(folder))]


def package_rule() -> list[str]:
    """Let the file tools read the folder that holds the ``deepgym`` package, which every command
    reads already (see :func:`~deepgym.factory.builder_reads.readable_paths`): an agent searches
    there for a module by its name."""
    return rule_alone('Read', Path(__file__).resolve().parents[2])


def closed_rules(builds: Path, readable: Sequence[Path], unreadable: Sequence[Path]) -> list[str]:
    """Close to the file tools what the sandbox closes to commands in the *readable* paths: the
    *unreadable* ones, there already or not, and the login copy of any build in *builds*. The
    file tools do not go by the sandbox (seen with Claude Code 2.1.358). One that is a readable
    path itself, as a source can be, is open to both."""
    inside = [path for path in unreadable if within(path, readable) and path not in readable]
    closed = [_named(str(path)) for path in inside]
    if within(builds, readable):
        closed.append(f'{_named(str(builds))}/*/home/auth.json')
    return [f'Read(/{path})' for path in closed]


def _named(path: str) -> str:
    """*path* in a rule. On macOS a rule lets the file tools read a path only if the rule has its
    letters composed, however the folder has them. On Linux it needs them as the folder has them
    (seen with Claude Code 2.1.358)."""
    composed = unicodedata.normalize('NFC', path) if sys.platform == 'darwin' else path
    return _PATTERN.sub(r'\\\1', composed.replace('\\', '\\' * 4))


def _has_twin(path: Path) -> bool:
    """Whether, as the build starts, the path of another file or folder differs from *path* in
    letter case only, as Gym from gym can on Linux. A rule for either names both (seen with Claude
    Code 2.1.358)."""
    here, others = Path(path.anchor), list[Path]()
    for name in path.parts[1:]:
        entries = [entry for folder in (here, *others) for entry in folder.glob('*')]
        here /= name
        named = [entry for entry in entries if entry.name.casefold() == name.casefold()]
        others = [entry for entry in named if not _same(entry, here)]
    return bool(others)


def _same(entry: Path, path: Path) -> bool:
    """Whether both lead to one file or folder. macOS finds it by its name in any letter case."""
    with suppress(OSError):  # A link to nothing.
        return entry.samefile(path)
    return False
