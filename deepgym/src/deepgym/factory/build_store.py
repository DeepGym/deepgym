"""Where build records live: the builder writes one as it runs, the DeepGym UI reads them.

A build keeps up to three files in :func:`builds_dir`, each named by the build's id:

- ``<id>.json`` is the :class:`~deepgym.factory.build_record.BuildRecord`. It is written
  whole each time, so a reader sees the old record or the new one, never half of one.
- ``<id>.jsonl`` is a headless build's session: one JSON object per stdout line of the agent
  CLI, appended as the lines arrive.
- ``<id>.lock`` is locked by the building process for as long as it lives. The kernel drops
  the lock when that process ends, however it ends, so a record that still says running
  while nobody holds the lock was left by a build that was stopped.

Beside them, the folder ``<id>/`` holds ``home/``, the agent CLI's own home for that build, the
words of its request if it got one, and while that CLI runs the copy of the source's Git history.

The record and the session are ASCII JSON: text an agent printed that is not valid Unicode
(half of an emoji) is kept as its escape, where UTF-8 could not hold it.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import re
import shutil
import sys
import threading
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from types import TracebackType
from uuid import uuid4

from pydantic import ConfigDict, JsonValue, TypeAdapter

from deepgym.factory.build_record import BUILD_ID_PATTERN, BuildRecord
from deepgym.file_writing import take_lock, write_atomically
from deepgym.json_reading import read_json
from deepgym.qa.report import QAReport
from deepgym.redaction import Scrub

logger = logging.getLogger(__name__)

BUILDS_DIR_ENV = 'DEEPGYM_BUILDS_DIR'
BUILD_ID_ENV = 'DEEPGYM_BUILD_ID'
"""Set by the DeepGym UI for a build it starts, so it knows which record to wait for."""

_ID = re.compile(BUILD_ID_PATTERN)


def builds_dir() -> Path:
    """Directory build records live in: ``$DEEPGYM_BUILDS_DIR``, default ``~/.deepgym/builds``.

    By its real path, also where the home folder is a link: a build names files in it to its
    agent, and the agent's sandbox has them at that path alone.
    """
    chosen = os.environ.get(BUILDS_DIR_ENV)
    return Path(os.path.realpath(chosen)) if chosen else usual_builds_dir()


def usual_builds_dir() -> Path:
    """The real path of ``~/.deepgym/builds``, the folder of every build that is given no other."""
    return Path(os.path.realpath(Path.home() / '.deepgym' / 'builds'))


def new_build_id() -> str:
    """Return the id of a build that starts now: ``$DEEPGYM_BUILD_ID``, else a fresh one.

    Raises:
        ValueError: If ``$DEEPGYM_BUILD_ID`` is not 32 lowercase hex digits. It names files.
    """
    chosen = os.environ.get(BUILD_ID_ENV)
    if chosen is None:
        return uuid4().hex
    if not _ID.fullmatch(chosen):
        raise ValueError(f'{BUILD_ID_ENV} must be 32 lowercase hex digits')
    return chosen


def build_file(directory: Path, build_id: str, suffix: str) -> Path:
    """Return the path of one of a build's files in *directory*: ``.json``, ``.jsonl``, ..."""
    return directory / f'{build_id}{suffix}'


def agent_home(directory: Path, build_id: str) -> Path:
    """The home of a build's agent CLI. It keeps its settings, login state and transcripts there,
    apart from the host's."""
    return build_file(directory, build_id, '') / 'home'


_EVENT = TypeAdapter(dict[str, JsonValue], config=ConfigDict(allow_inf_nan=False))
"""What a line must be to count as an event: a JSON object any reader can be sent."""


def session_events(text: str) -> list[dict[str, JsonValue]]:
    """Read session text as events: a JSON object line as it is, any other as ``{'stdout': line}``.

    The agent CLI's stdout is read this way, and so is the session file kept from it. A line
    Python reads as an object but JSON cannot carry (it holds NaN or an infinity, or is nested
    deeper than can be followed) is one of the others: it is kept whole, as text.
    """
    events: list[dict[str, JsonValue]] = []
    for line in text.split('\n'):
        if not line:
            continue
        try:
            events.append(_EVENT.validate_python(read_json(line)))
        except ValueError:
            events.append({'stdout': line})
    return events


def _line(event: JsonValue) -> str:
    return json.dumps(event, separators=(',', ':')) + '\n'


def _hold(path: Path, *, again: bool) -> int:
    """Create *path*, or open that of a build that runs *again*, and lock it until this process
    closes it or ends.

    Raises:
        FileExistsError: If a new *path* exists: another build has its id.
        BlockingIOError: If another process has locked it.
    """
    fd = os.open(path, os.O_WRONLY | (0 if again else os.O_CREAT | os.O_EXCL), 0o600)
    try:
        take_lock(fd, wait=False)  # Windows has none: a build ends at its launch there (run_cli).
    except OSError:
        os.close(fd)
        raise
    return fd


def _held(path: Path) -> bool:
    """Whether a living process holds the lock at *path*."""
    if os.name != 'posix':
        return False
    import fcntl

    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


class BuildLog:
    """Keep one build's record current while the build runs.

    Use it as a context manager around the build: an error that leaves it is written as how
    the build ended. Only the first write can fail the build. A later one that fails is said
    once on stderr and the build goes on: a finished gate is worth more than its record. The
    file is written redacted (see :meth:`BuildRecord.redacted`); :attr:`record` is whole.
    """

    def __init__(self, record: BuildRecord, directory: Path, lock: int, scrub: Scrub) -> None:
        self.record = record
        self._directory = directory
        self._lock = lock
        self._scrub = scrub
        self._warned = False
        # The agent CLI's lines arrive on their own thread, the final session on the main one.
        self._session = threading.Lock()
        self._live = True

    @classmethod
    def start(cls, record: BuildRecord, scrub: Scrub, *, again: bool = False) -> BuildLog:
        """Lock and write *record* in :func:`builds_dir`, before the agent starts. *scrub* is
        the build's redaction, which the session and the authoring trace use too. A build that
        runs *again* has its record there already.

        Raises:
            ValueError: If the record cannot be written, or its id is taken, or if the build that
                shall run *again* still does.
        """
        directory = builds_dir()
        try:
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            lock = _hold(build_file(directory, record.id, '.lock'), again=again)
            log = cls(record, directory, lock, scrub)
            try:
                log._save()
            except OSError:
                os.close(log._lock)
                raise
        except BlockingIOError as exc:
            raise ValueError(f'The build in {record.workspace} still runs') from exc
        except OSError as exc:
            raise ValueError(f'Cannot write the build record in {directory}: {exc}') from exc
        return log

    def __enter__(self) -> BuildLog:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Write what stopped the build, if anything did, then let go of the lock."""
        if error is not None:
            self._replace(self.record.stopped(error, datetime.now(timezone.utc)))
        os.close(self._lock)

    def agent_home(self) -> Path:
        """Create the build's own folder and a new, empty home in it for the agent CLI."""
        home = agent_home(self._directory, self.record.id)
        home.parent.mkdir(mode=0o700)
        home.mkdir(mode=0o700)
        return home

    def earlier(self) -> list[dict[str, JsonValue]]:
        """Return the session that a build which runs again has so far. A last line that is not
        whole, as after a loss of power, goes from its file too."""
        events = read_events(self._directory, self.record.id)
        self._write(lambda: self._keep(events))
        return events

    def update(self, **changes: str) -> None:
        """Change fields of the record and write it."""
        self._replace(self.record.model_copy(update=changes))

    def gated(self, report: QAReport, environment_sha256: str | None) -> None:
        """Write the gate's *report* on the gym with that hash: the build ends with it."""
        self._replace(self.record.gated(report, environment_sha256, datetime.now(timezone.utc)))

    def event(self, event: JsonValue) -> None:
        """Append one stdout event of the agent CLI to the session, until that is final."""
        with self._session:
            if self._live:
                self._write(lambda: self._append(event))

    def session(self, events: Sequence[JsonValue]) -> None:
        """Replace the session with *events*, the whole stream redacted as one. It is final."""
        with self._session:
            self._live = False
            self._write(lambda: self._keep(events))

    def failed(self, error: Exception) -> None:
        """Say on stderr, the first time only, that the record is missing something."""
        if not self._warned:
            self._warned = True
            print(f'Build record could not be written: {error}', file=sys.stderr)

    def _replace(self, record: BuildRecord) -> None:
        self.record = record
        self._write(self._save)

    def _save(self) -> None:
        stored = self.record.redacted(self._scrub).model_dump(mode='json')
        text = json.dumps(stored, indent=2) + '\n'
        write_atomically(build_file(self._directory, self.record.id, '.json'), text)

    def _keep(self, events: Sequence[JsonValue]) -> None:
        path = build_file(self._directory, self.record.id, '.jsonl')
        write_atomically(path, ''.join(map(_line, events)))

    def _append(self, event: JsonValue) -> None:
        path = build_file(self._directory, self.record.id, '.jsonl')
        with open(os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600), 'ab') as session:
            session.write(_line(event).encode('ascii'))

    def _write(self, action: Callable[[], None]) -> None:
        try:
            action()
        except OSError as exc:
            self.failed(exc)


@functools.cache
def _warn_skipped(path: Path, why: str) -> None:
    """Say once per process that the record at *path* cannot be read: ``deepgym check`` reads all
    of them again for each gym of a set."""
    logger.warning('Skipping build record %s: %s', path, why)


def _stored(path: Path) -> BuildRecord | None:
    """Return the record in the file at *path*, or None if there is none to read."""
    try:
        return BuildRecord.model_validate(read_json(path.read_text(encoding='utf-8')))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        _warn_skipped(path, str(exc))
        return None


def _read(path: Path) -> BuildRecord | None:
    """Read the record at *path* as it stands now, or None if there is none to read."""
    record = _stored(path)
    if record is None or record.status != 'running' or _held(path.with_suffix('.lock')):
        return record
    # Nobody holds the lock, so the build is over. It writes how it ended before it lets go
    # of the lock, and it may have done both since the read above: read again.
    record = _stored(path)
    if record is None or record.status != 'running':
        return record
    # Its process is gone. Ctrl-C writes this status itself; a kill or a crash cannot.
    return record.model_copy(update={'status': 'interrupted'})


def load_build(directory: Path, build_id: str) -> BuildRecord | None:
    """Return the record of *build_id* in *directory*, or None if it has none.

    An id that is not 32 lowercase hex digits has none: it never becomes part of a path.
    """
    return _read(build_file(directory, build_id, '.json')) if _ID.fullmatch(build_id) else None


def load_builds(directory: Path) -> list[BuildRecord]:
    """Read every record in *directory*, newest first; an unreadable one is logged and skipped."""
    # ponytail: reads every record on each call. Index them if a folder reaches thousands.
    paths = (path for path in directory.glob('*.json') if _ID.fullmatch(path.stem))
    records = [record for path in paths if (record := _read(path)) is not None]
    return sorted(records, key=lambda record: (record.started_at, record.id), reverse=True)


def left_in_homes(directory: Path, name: str) -> list[Path]:
    """Return each file *name* in the agent home of a build in *directory* that has ended: no
    living process holds its lock. Only a regular file in a build's own home counts: one that
    is a link, or sits in a home or build folder that is one, or is not a file, is logged and
    left out, as the build did not write it."""
    left = []
    for path in directory.glob(f'*/home/{name}'):
        if not _ID.fullmatch(build_id := path.parent.parent.name):
            continue
        if any(os.path.islink(part) for part in (path.parent.parent, path.parent, path)):
            logger.warning('Skipping %s: it, its home or its build folder is a link', path)
        elif not os.path.isfile(path):
            logger.warning('Skipping %s: it is not a file', path)
        elif not _held(build_file(directory, build_id, '.lock')):
            left.append(path)
    return left


def remove_left_folders(directory: Path, name: str) -> None:
    """Remove each folder *name*, a glob, that a build in *directory* left in its own folder: one
    that was killed (SIGKILL) could not. A build that still runs keeps its own."""
    for path in directory.glob(f'*/{name}'):
        build_id = path.parent.name
        ended = _ID.fullmatch(build_id) and not _held(build_file(directory, build_id, '.lock'))
        if ended and not path.parent.is_symlink():
            shutil.rmtree(path, ignore_errors=True)


def read_events(directory: Path, build_id: str) -> list[dict[str, JsonValue]]:
    """Return the session of a headless build so far: every whole line of it, in order."""
    try:
        text = build_file(directory, build_id, '.jsonl').read_text(encoding='utf-8')
    except FileNotFoundError:
        return []
    # What follows the last newline is a line still being written.
    return session_events(text.rpartition('\n')[0])
