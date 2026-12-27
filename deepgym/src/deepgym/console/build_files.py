"""The files a build's agent left in its workspace, read without ever following a link.

The agent writes the workspace, and may still be writing it, so nothing in it is trusted to
stay what it was: a folder is opened inside the folder before it, never by its full path.
A file is a regular file that no second name links to, as it is for the gate when it copies
a gym: a symbolic link and a hard link can both point out of the workspace.
"""

from __future__ import annotations

import logging
import os
import stat
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import PurePosixPath

from deepgym.console.build_schemas import BuildFile, BuildFileContent
from deepgym.factory.build_record import BuildRecord
from deepgym.factory.builder_gate import is_single_regular_file, open_directory, open_regular_file
from deepgym.factory.builder_preview import PREVIEW_DIR
from deepgym.factory.builder_request import REQUEST_FILE
from deepgym.factory.builder_temp import TMP_DIR

logger = logging.getLogger(__name__)


def _files_below(top: int, record: BuildRecord) -> Iterator[BuildFile]:
    """Yield every file below *top*, the open workspace of *record*'s build.

    What the walk cannot read is left out, and the log says so, once for each kind of error:
    a name whose status cannot be read, a folder that cannot be opened, and everything after
    the point where the walk cannot go on. os.fwalk keeps one folder open for each level it
    is down, and before Python 3.12 it also calls itself for each level, about a thousand of
    them at most. A name that is gone by the time the walk reaches it is no loss, and is not
    logged.
    """
    own = {record.guide, PREVIEW_DIR, TMP_DIR}
    if record.request:
        own.add(REQUEST_FILE)
    logged: set[str] = set()

    def left_out(exc: OSError | RecursionError) -> None:
        # The line names no file, so every name kept out for one reason would log the same.
        reason = repr(exc)
        if isinstance(exc, FileNotFoundError) or reason in logged:
            return
        logged.add(reason)
        logger.warning('The files of build %s are not listed in full: %s', record.id, reason)

    def status(name: str, folder: int) -> os.stat_result | None:
        try:
            return os.stat(name, dir_fd=folder, follow_symlinks=False)  # A link's own.
        except OSError as exc:
            left_out(exc)
            return None

    try:
        for folder, folders, names, fd in os.fwalk('.', dir_fd=top, onerror=left_out):
            skipped = own if folder == '.' else ()
            listed = [name for name in (*folders, *names) if name not in skipped]
            # os.fwalk takes a link to a folder for a folder, and opens what it points at
            # before it tells them apart. It goes down only into what *folders* still holds,
            # so with nothing in there but real folders it opens nothing else.
            folders.clear()
            for name in listed:
                info = status(name, fd)
                if info is None:
                    continue
                if stat.S_ISDIR(info.st_mode):
                    folders.append(name)
                elif is_single_regular_file(info):
                    yield BuildFile(path=str(PurePosixPath(folder, name)), bytes=info.st_size)
    except (OSError, RecursionError) as exc:
        left_out(exc)


def list_files(record: BuildRecord) -> list[BuildFile]:
    """List every file in the workspace of *record*'s build, by path.

    The builder's own files at the top are left out: its guide for the agent, the words of its
    request, the QA preview folder and Codex's temporary folder. A link is neither listed nor
    followed.
    """
    try:
        with open_directory(record.workspace) as top:
            files = list(_files_below(top, record))
    except OSError:  # The workspace is gone, or is no longer a folder.
        return []
    return sorted(files, key=lambda file: file.path)


def read_file(record: BuildRecord, path: str) -> BuildFileContent | None:
    """Return the file at *path* in the workspace of *record*'s build, whole.

    Args:
        record: The build.
        path: Forward-slash path below the workspace, as :func:`list_files` gives it.

    Returns:
        The file, or None if *path* does not name a file inside the workspace: a part that
        is empty, ``.`` or ``..``, a symbolic link anywhere on the way, a file with a second
        name, a folder, a pipe or nothing at all.

    Raises:
        PermissionError: If the file, or a folder on the way to it, is there but this
            process may not read it.
    """
    *folders, name = path.split('/')
    if '\0' in path or any(part in ('', '.', '..') for part in (*folders, name)):
        return None
    try:
        with ExitStack() as opened:
            folder = opened.enter_context(open_directory(record.workspace))
            for part in folders:
                folder = opened.enter_context(open_directory(part, folder))
            with open_regular_file(name, folder) as file:
                data = file.read()
    except PermissionError:
        raise  # It is there: never answered as missing.
    except (OSError, ValueError):  # ValueError: not a regular file, or it has a second name.
        return None
    try:
        text = data.decode('utf-8')
    except UnicodeDecodeError:
        text = None
    return BuildFileContent(path=path, bytes=len(data), text=text)
