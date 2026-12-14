"""Refuse a local source that Claude Code's permission rules cannot let it read alone."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlsplit

_UNNAMED_SOURCE = (
    'Claude Code cannot author a gym from a local source with ? in its path. Its permission '
    'rules read ? as any character, so no rule lets its file tools read that source alone '
    '(seen with Claude Code 2.1.346). Move or rename the source so that its path has no ?, '
    'then build again.'
)
_SPACE_ENDED_SOURCE = (
    'Claude Code cannot author a gym from a local source with a name in its path that ends in '
    'whitespace or in U+FEFF, a character that does not show. Its file tools ask before they '
    'read such a path or read the path without that ending instead, and a permission rule for '
    'it lets them read that other path (seen with Claude Code 2.1.346). Move or rename the '
    'source so that no name in its path ends in whitespace or U+FEFF, then build again.'
)
_DOT_ENDED_SOURCE = (
    'Claude Code cannot author a gym from a local source with a name in its path that ends in '
    'a dot. Its file tools ask before each read of such a path, even with a permission rule '
    'that allows it (seen with Claude Code 2.1.346). Move or rename the source so that no name '
    'in its path ends in a dot, then build again.'
)
_ESCAPED_PAREN_SOURCE = (
    'Claude Code cannot author a gym from a local source with \\( or \\) in its path. The '
    'permission rule for such a path does not let its file tools read the source, so they ask '
    'before each read (seen with Claude Code 2.1.346). Move or rename the source so that its '
    'path has no \\( or \\), then build again.'
)


class AgentRefusedError(ValueError):
    """The builder cannot keep this CLI, or this build mode of it, inside its sandbox."""


def check_source(agent: str, source: str) -> None:
    """Refuse a Claude Code build from a local source that no Read rule lets it read alone.

    Raises:
        AgentRefusedError: With the reason.
    """
    if agent != 'claude' or urlsplit(source).scheme in {'http', 'https'}:
        return
    if '?' in source:
        raise AgentRefusedError(_UNNAMED_SOURCE)
    if '\\(' in source or '\\)' in source:
        raise AgentRefusedError(_ESCAPED_PAREN_SOURCE)
    parts = Path(source).parts
    # Claude Code trims a name as JavaScript does, and U+FEFF is the one character that trim
    # removes and str.isspace() does not count.
    if any(part[-1:].isspace() or part.endswith('\ufeff') for part in parts):
        raise AgentRefusedError(_SPACE_ENDED_SOURCE)
    if any(part.endswith('.') for part in parts):
        raise AgentRefusedError(_DOT_ENDED_SOURCE)
