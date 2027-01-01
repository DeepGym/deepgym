"""Several files for a sandbox in one go. One by one, a gym's files can take longer than the rest of
its grading."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from math import ceil, inf
from tarfile import BLOCKSIZE
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from deepgym.sandboxes.protocol import Sandbox

File = tuple[bytes, str]
"""A file's content, and its path in the sandbox."""

PORTION_BYTES = 1_000_000
"""The most that goes together, as tar counts it. E2B takes a thousand times as much in one request,
but a request has one minute, where each file had one for itself. So each of 48 gradings at once
still gets its portion through on a line of 1 MB a second. A larger file goes alone. And as a file
counts even if it is empty, the names of a portion always fit on a command line."""

_PLAIN = re.compile(r'(?!.{101})/?[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*')
"""The paths that may go together: at most 100 characters, none of them special. In a request for
several files, E2B's client writes ``%22`` for a ``"`` and says nothing of it, an old tar cuts a
longer name, and one with a slash at its end is a folder to tar."""


def upload_all(
    files: Iterable[File],
    one: Callable[[bytes, str], None],
    together: Callable[[Sequence[File]], bool] | None,
) -> None:
    """Write *files*, in their order.

    Args:
        files: The files.
        one: Writes a single file, and raises what is wrong if it can't.
        together: Writes several and returns whether they all are there, or None if there is no way
            to do that. Once it fails, that portion and the rest go one by one, so the time that it
            took is lost only once.
    """
    for portion in _portions(files):
        if together and len(portion) > 1:
            if together(portion):
                continue
            together = None
        for content, path in portion:
            one(content, path)


def upload_to(sandbox: Sandbox, files: Iterable[File]) -> None:
    """Write *files* as root into *sandbox*, together if its class has a way to."""
    upload_all(files, sandbox.upload, getattr(sandbox, 'upload_together', None))


def _portions(files: Iterable[File]) -> Iterator[list[File]]:
    """*files* in portions of at most :data:`PORTION_BYTES`. One that is larger, or whose path is
    not plain, is a portion of its own."""
    portion: list[File] = []
    size: float = 0
    for content, path in files:
        blocks = 1 + ceil(len(content) / BLOCKSIZE)  # its header, then its content
        weight = blocks * BLOCKSIZE if _PLAIN.fullmatch(path) else inf
        if portion and size + weight > PORTION_BYTES:
            yield portion
            portion, size = [], 0
        portion.append((content, path))
        size += weight
    if portion:
        yield portion
