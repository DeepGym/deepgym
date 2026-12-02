"""Index of the trace files ``dg.trace`` writes, re-reading a file only when it changes."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from deepgym.traces import TRACE_READ_ERRORS, TraceSummary, is_trace_file, read_summary

logger = logging.getLogger(__name__)

# What a file held when last read: a trace's summary, another JSONL file, or a broken trace;
# or that it is a link to a file outside the directory, which is never read.
_Entry = TraceSummary | Literal['not_trace', 'unreadable', 'outside']


class TraceScan(BaseModel):
    """The traces in a directory, as of one scan."""

    model_config = ConfigDict(frozen=True)

    traces: tuple[TraceSummary, ...]
    """One summary per trace id, oldest first."""

    unreadable: int
    """Trace files left out because they could not be read (each is logged)."""


class TraceIndex:
    """Summaries of the trace files in one directory, each read again only once it changes.

    A file is re-read when its modification time or size changes, so a scan after the
    first costs a directory listing and a stat per file. Other ``.jsonl`` files there (an
    export, say) are skipped, and so are links to files outside the directory, which are
    never read. Copies of one trace count once: the copy that got furthest (most steps,
    then scored, then finished). Safe to share between threads.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._entries: dict[Path, tuple[tuple[int, int], _Entry]] = {}
        self._lock = threading.Lock()

    def scan(self) -> TraceScan:
        """Summarize every trace in the directory, reading only new and changed files.

        Returns:
            The traces, oldest first, and how many trace files could not be read.
        """
        traces, unreadable = self._refresh()
        summaries = sorted(
            (summary for summary, _ in traces.values()),
            key=lambda summary: summary.provenance.started_at,
        )
        return TraceScan(traces=tuple(summaries), unreadable=unreadable)

    def path_for(self, trace_id: str) -> Path | None:
        """Return the file the trace *trace_id* is read from, or None if there is none."""
        found = self._refresh()[0].get(trace_id)
        return None if found is None else found[1]

    def _refresh(self) -> tuple[dict[str, tuple[TraceSummary, Path]], int]:
        """Re-read new and changed files; return each trace's furthest copy and its file,
        by trace id, and how many trace files could not be read."""
        # ponytail: one lock, so a first scan of many files makes concurrent scans wait.
        with self._lock:
            root = self.directory.resolve()
            entries: dict[Path, tuple[tuple[int, int], _Entry]] = {}
            for path in self.directory.glob('*.jsonl'):
                try:
                    resolved = path.resolve(strict=True)
                    stat = resolved.stat()
                except OSError:
                    continue  # deleted since the listing, or a broken link
                version = (stat.st_mtime_ns, stat.st_size)
                inside = resolved.is_relative_to(root)
                cached = self._entries.get(path)
                # Checked every scan: a link can be pointed elsewhere without the stat changing.
                if cached is None or cached[0] != version or (cached[1] == 'outside') == inside:
                    cached = (version, _read(resolved) if inside else _outside(path, resolved))
                entries[path] = cached
            self._entries = entries
        traces: dict[str, tuple[TraceSummary, Path]] = {}
        for path, (_, entry) in sorted(entries.items()):
            if not isinstance(entry, TraceSummary):
                continue
            kept = traces.get(entry.trace_id)
            if kept is None or _progress(entry) > _progress(kept[0]):
                traces[entry.trace_id] = (entry, path)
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


def _progress(summary: TraceSummary) -> tuple[int, bool, bool]:
    """How far a copy of a trace got: steps, then whether it was scored, then finished."""
    return summary.steps, summary.result is not None, summary.finished_at is not None
