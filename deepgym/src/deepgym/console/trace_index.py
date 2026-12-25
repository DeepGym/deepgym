"""Index of the trace files ``dg.trace`` writes, re-reading a file only when it changes."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from stat import S_ISLNK
from typing import Literal

from pydantic import BaseModel, ConfigDict

from deepgym.traces import TRACE_READ_ERRORS, TraceSummary, is_trace_file, read_summary
from deepgym.traces.copies import progress

logger = logging.getLogger(__name__)

# What a file held when last read: a trace's summary, another JSONL file, or a broken trace;
# or that it is a link to a file outside the directory, which is never read.
_Entry = TraceSummary | Literal['not_trace', 'unreadable', 'outside']


class TraceScan(BaseModel):
    """The traces in a directory, as of one scan."""

    model_config = ConfigDict(frozen=True)

    traces: tuple[TraceSummary, ...]
    """One summary per trace id, oldest first: that of the copy that got furthest."""

    paths: dict[str, tuple[Path, ...]]
    """Every file holding a copy of each trace, by trace id: first the one its summary was
    read from."""

    unreadable: int
    """Trace files left out because they could not be read (each is logged)."""


class TraceIndex:
    """Summaries of the trace files in one directory, each read again only once it changes.

    A file is re-read when its modification time or size changes, so a scan after the
    first costs a directory listing and a stat per file. Other ``.jsonl`` files there (an
    export, say) are skipped, and so are links to files outside the directory, which are
    never read. Copies of one trace count once, as the copy that got furthest, ranked as
    :func:`~deepgym.traces.merge_copies` ranks them; a summary can't say whether the
    copies agree, so a scan names every file of each trace for whoever reads them in full.
    Safe to share between threads.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._entries: dict[Path, tuple[tuple[int, int], _Entry]] = {}
        self._lock = threading.Lock()

    def scan(self, trace_id: str | None = None) -> TraceScan:
        """Summarize the traces in the directory, reading only new and changed files.

        Args:
            trace_id: Keep only this trace and those whose id differs from it only in case,
                as :meth:`EpisodeStore.held_traces` does; None keeps every trace.

        Returns:
            The traces, oldest first, the files holding each, and how many trace files in
            the directory could not be read.
        """
        traces, unreadable = self._refresh()
        if trace_id is not None:
            key = trace_id.casefold()
            traces = {found: held for found, held in traces.items() if found.casefold() == key}
        summaries = sorted(
            (held[0][0] for held in traces.values()),
            key=lambda summary: summary.provenance.started_at,
        )
        return TraceScan(
            traces=tuple(summaries),
            paths={found: tuple(path for _, path in held) for found, held in traces.items()},
            unreadable=unreadable,
        )

    def path_for(self, trace_id: str) -> Path | None:
        """Return the file the trace *trace_id* is read from, or None if there is none."""
        found = self._refresh()[0].get(trace_id)
        return None if found is None else found[0][1]

    def _refresh(self) -> tuple[dict[str, list[tuple[TraceSummary, Path]]], int]:
        """Re-read new and changed files; return every copy of each trace with its file,
        by trace id, the furthest copy first, and how many trace files could not be read."""
        # ponytail: one lock, so a first scan of many files makes concurrent scans wait.
        with self._lock:
            root = self.directory.resolve()
            entries: dict[Path, tuple[tuple[int, int], _Entry]] = {}
            for path in self.directory.glob('*.jsonl'):
                try:
                    # Only a link leads elsewhere; resolving asks the disk about every folder
                    # above the file.
                    resolved, stat = root / path.name, path.lstat()
                    if link := S_ISLNK(stat.st_mode):
                        resolved = path.resolve(strict=True)
                        stat = resolved.stat()
                except OSError:
                    continue  # deleted since the listing, or a broken link
                version = (stat.st_mtime_ns, stat.st_size)
                inside = not link or resolved.is_relative_to(root)
                cached = self._entries.get(path)
                # Checked every scan: a link can be pointed elsewhere without the stat changing.
                if cached is None or cached[0] != version or (cached[1] == 'outside') == inside:
                    cached = (version, _read(resolved) if inside else _outside(path, resolved))
                entries[path] = cached
            self._entries = entries
        traces: dict[str, list[tuple[TraceSummary, Path]]] = {}
        for path, (_, entry) in sorted(entries.items()):
            if isinstance(entry, TraceSummary):
                traces.setdefault(entry.trace_id, []).append((entry, path))
        for held in traces.values():
            # A stable sort: of copies that got equally far, the first file by name leads.
            held.sort(key=lambda copy: progress(copy[0]), reverse=True)
        return traces, sum(entry == 'unreadable' for _, entry in entries.values())


def _read(path: Path) -> _Entry:
    """Summarize the file at *path*, or say why it has no summary."""
    try:
        return read_summary(path) if is_trace_file(path) else 'not_trace'
    except TRACE_READ_ERRORS as exc:
        logger.warning('Skipping unreadable trace %s: %s', path, exc)
        return 'unreadable'


def _outside(path: Path, target: Path) -> _Entry:
    """Skip *path*, a link to *target* outside the traces directory, without reading it."""
    logger.warning('Skipping %s: it links to %s, outside the traces directory', path, target)
    return 'outside'
