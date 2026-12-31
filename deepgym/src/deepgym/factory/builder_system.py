"""The system's own folders a build's commands read: what a process needs to start."""

import os
import sys
from pathlib import Path

# Programs, libraries, settings and devices on macOS, and the links /etc, /tmp and /var at the
# top, whose own entries a path through them reads. Allowing a link's path allows that entry,
# not where it leads (seen with Claude Code 2.1.346).
_MACOS = (
    *('/bin', '/sbin', '/usr/bin', '/usr/sbin', '/usr/lib', '/usr/libexec', '/usr/share'),
    *('/System', '/Library/Apple', '/private/etc', '/dev', '/etc', '/tmp', '/var'),
)
# Codex's own list for Linux (Codex 0.177.1), with /dev and /proc.
_LINUX = ('/bin', '/sbin', '/usr', '/etc', '/lib', '/lib64', '/nix/store', '/dev', '/proc')
# macOS's folder of links that /bin/sh follows to its shell (sh) and the developer tools, such
# as /usr/bin/git, to the real programs (developer_dir); older systems keep that one in /var/db.
_SELECT = Path('/private/var/select')
_DEVELOPER = (_SELECT / 'developer_dir', Path('/private/var/db/xcode_select_link'))
# What macOS's own Perl (with its scripts, such as shasum), expect and Ruby need to start besides
# that. Codex's list lacks all three (0.180.0).
_LIBRARIES = tuple(map(Path, ('/System/Library/Perl', '/System/Library/Tcl', '/Library/Ruby')))


def system_paths() -> tuple[str, ...]:
    """The system's folders every process needs to start, on this machine's system, for Claude
    Code. Codex keeps its own list of them."""
    return _MACOS if sys.platform == 'darwin' else _LINUX


def system_libraries() -> list[Path]:
    """The libraries of macOS's own Perl, expect and Ruby, without which they do not start."""
    return [path for path in _LIBRARIES if path.is_dir()]


def selected_tools() -> list[Path]:
    """On macOS, the folder of links /bin/sh and the developer tools follow, the older
    developer link, and the folder of developer tools a developer link leads to."""
    links = [link for link in _DEVELOPER if os.path.lexists(link)]
    found = [path for path in (_SELECT, _DEVELOPER[1]) if os.path.lexists(path)]
    return [*found, *(Path(os.path.realpath(link)) for link in links)]
