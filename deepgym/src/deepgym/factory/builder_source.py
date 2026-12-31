"""Refuse a local source that a build's agent cannot read alone."""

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
    'whitespace or in U+FEFF, a character that does not show. Move or rename the source so '
    'that no name in its path ends in whitespace or U+FEFF, then build again.'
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
    """The builder starts no such build: it cannot keep this CLI, or this build mode of it, inside
    its sandbox, or nobody agreed to run the agent's grader without one."""


def check_source(agent: str, source: str) -> None:
    """Refuse a build from a local source that its *agent* cannot read without more than that.

    Raises:
        AgentRefusedError: With the reason.
    """
    if urlsplit(source).scheme in {'http', 'https'}:
        return
    # The store of the builds loads this module, by way of its records.
    from deepgym.factory.builds_apart import check_apart, check_no_build

    check_no_build(Path(source))
    check_apart(source, is_source=True)
    if agent == 'claude':
        check_rule(source)


def check_rule(source: str) -> None:
    """Refuse a local *source* that no Read rule lets Claude Code read alone.

    Raises:
        AgentRefusedError: With the reason.
    """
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
