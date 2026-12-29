"""List the files in a sandbox and tell which ones an episode changed.

An agent that works through a desktop saves files from the applications it drives, so no
action of the episode names them. :data:`LISTING_SCRIPT` lists the regular files under the
folders it is given, :func:`parse_listing` reads what it printed, and :func:`changed_files`
compares two listings. Only paths, sizes and modification times are read, never contents.
"""

from collections.abc import Mapping
from typing import Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from deepgym.json_reading import read_json

# ponytail: os.fwalk holds one open descriptor per folder level, and up to Python 3.13 it
# also recurses once per level, so a tree nested deeper than the open-file limit or about
# 1000 levels ends the listing with an error (the trace records files_unlisted). A walk
# with its own stack that closes each folder once read would lift both.
LISTING_SCRIPT = """\
import json, os, stat, sys


def raise_unless_gone(error):
    if not isinstance(error, FileNotFoundError):
        raise error


def shown(path):
    # A backslash is doubled before a byte that is not UTF-8 becomes \\xNN, so no two
    # paths read the same: a name with those four characters reads \\\\xNN.
    return path.replace(b'\\\\', b'\\\\\\\\').decode('utf-8', 'backslashreplace')


if __name__ == '__main__':  # as python -c runs it; a test may define shown alone
    lines = []
    for root in sys.argv[1:]:
        try:
            if not stat.S_ISDIR(os.lstat(root).st_mode):
                continue
        except FileNotFoundError:
            continue
        for folder, _, names, folder_fd in os.fwalk(root, onerror=raise_unless_gone):
            for name in names:
                try:
                    found = os.stat(name, dir_fd=folder_fd, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if stat.S_ISREG(found.st_mode):
                    path = shown(os.fsencode(os.path.join(folder, name)))
                    lines.append(json.dumps([path, found.st_size, found.st_mtime_ns]))
    print(*lines, json.dumps({'files': len(lines)}), sep='\\n')
"""
"""Python source that lists the regular files under the folders it is given.

Run it as ``python3 -I -c <source> <folder> [<folder>...]``; it needs the standard library
only. It walks each folder with ``os.fwalk``, by folder descriptor, and reads each entry
relative to its folder's descriptor, so it follows no link and no path grows too long to
open: a linked folder is not entered, nor is a folder swapped for a link during the walk,
a folder given as a link is not walked, and links, FIFOs, sockets and devices are not
listed. A folder that does not exist is skipped, and so is an entry that goes away during
the walk. Anything else it cannot read ends it with that error and nothing else printed,
as it prints only once the walk is done.

It prints one JSON line per file, ``[path, size, mtime_ns]``, with a backslash in a path
written as ``\\\\`` and the bytes that are not UTF-8 as ``\\xNN``, so no two paths read the
same. Then one last line ``{"files": <lines printed>}``, so a listing that was cut on its
way back can be told from a whole one.
"""


class FileStat(NamedTuple):
    """What a listing keeps of one file."""

    size: int
    """Its size in bytes."""

    mtime_ns: int
    """When it was last modified, in nanoseconds since the epoch."""


class ChangedFile(BaseModel):
    """One file that differs between two listings."""

    model_config = ConfigDict(frozen=True)

    path: str
    """Its absolute path, as :data:`LISTING_SCRIPT` prints it."""

    change: Literal['created', 'changed', 'deleted']
    """``changed`` is another size or modification time than before."""

    size_bytes: int | None = Field(ge=0)
    """Its size in the later listing; None for a deleted file."""


def parse_listing(output: str) -> dict[str, FileStat]:
    """Read what :data:`LISTING_SCRIPT` printed.

    Args:
        output: Everything the script printed.

    Returns:
        The size and modification time of each file, by path.

    Raises:
        ValueError: If the last line is not the count of the file lines before it (the
            output was cut, or something else was printed), a line is not a file line, or
            two lines name one path: never a shorter list.
    """
    *file_lines, last = output.splitlines() or ['']
    if _parsed(last) != {'files': len(file_lines)}:
        raise ValueError(
            f'the listing ends with {last!r}, not with the count of its {len(file_lines)} '
            'file lines'
        )
    files = dict(map(_file, file_lines))
    if len(files) != len(file_lines):
        raise ValueError(f'the listing names {len(file_lines) - len(files)} path(s) twice')
    return files


def changed_files(
    before: Mapping[str, FileStat], after: Mapping[str, FileStat]
) -> tuple[ChangedFile, ...]:
    """Compare two listings of the same folders.

    Args:
        before: The earlier listing.
        after: The later listing.

    Returns:
        Every file that is only in *after* (``created``), only in *before* (``deleted``),
        or in both with another size or modification time (``changed``), sorted by path.
        A file that is the same in both is left out.
    """
    changes: list[ChangedFile] = []
    for path in sorted(before.keys() | after.keys()):
        was, now = before.get(path), after.get(path)
        if now is None:
            changes.append(ChangedFile(path=path, change='deleted', size_bytes=None))
        elif was != now:
            change = 'created' if was is None else 'changed'
            changes.append(ChangedFile(path=path, change=change, size_bytes=now.size))
    return tuple(changes)


def _file(line: str) -> tuple[str, FileStat]:
    """Return the path and the stat of one file line of a listing.

    Raises:
        ValueError: If *line* is not a file line.
    """
    match _parsed(line):
        case [str(path), int(size), int(mtime_ns)]:
            return path, FileStat(size, mtime_ns)
    raise ValueError(f'not a file line of a listing: {line!r}')


def _parsed(line: str) -> object:
    """Return *line* as JSON, or None when it is not JSON (None is no line of a listing)."""
    try:
        return read_json(line)
    except ValueError:
        return None
