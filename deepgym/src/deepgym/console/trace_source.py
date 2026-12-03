"""Every trace the console reads, one per trace id: the copies its database holds
(``record_episode``) merged with the trace files ``dg.trace`` writes.

One identity rule covers both places. Copies of a trace are merged as
:func:`deepgym.traces.merge_copies` merges them, and what doesn't read as one trace is left
out and reported: copies that disagree, and ids that differ only in case.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

from deepgym.console.episode_store import HeldTraces, case_collisions
from deepgym.console.schemas import TraceConflict, TraceSource
from deepgym.console.trace_index import TraceScan
from deepgym.traces import TRACE_READ_ERRORS, Trace, TraceSummary, merge_copies

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MergedTraces:
    """The traces of the console database and of the traces directory, one per trace id.

    A dataclass, not a model: it holds the exceptions of ``unread`` and is passed between
    the console's readers, never validated or sent in a response.
    """

    whole: dict[str, Trace]
    """Each trace read in full: one the database holds, or that several trace files hold,
    its copies merged."""
    files: dict[str, TraceSummary]
    """Each trace listed from a trace file's summary, its steps unparsed: one a single file
    alone holds, or one none of whose files read in full (see ``unread``)."""
    sources: dict[str, list[TraceSource]]
    """Where the copies of each trace in ``whole`` and ``files`` were read from."""
    conflicts: tuple[TraceConflict, ...]
    """The ids left out of both, the database's own conflicts first."""
    unread: dict[str, tuple[Exception, ...]]
    """By trace id, why each file read for its merge was left out of it: the file doesn't
    read in full, or holds another trace by now. Such a file is no copy of the trace."""


def merge_sources(held: HeldTraces, scan: TraceScan, load: Callable[[Path], Trace]) -> MergedTraces:
    """Merge what the console database holds with the trace files, one trace per id.

    A trace with more than one copy (in the database and a file, or in several files) has
    each of its files read in full and every copy merged. A file that doesn't read in full
    is logged, left out of the merge and named in ``unread``. A file never brings back an id
    the database already left out as a conflict.

    Args:
        held: The database's traces (``EpisodeStore.held_traces``).
        scan: The trace files, narrowed to the same ids as *held* if it was.
        load: Read a trace file in full, as :func:`deepgym.traces.load_trace` does.

    Returns:
        The traces by id, where each was read from, the ids left out, and the files left
        out of a merge.
    """
    whole = {trace.trace_id: trace for trace in held.traces}
    files: dict[str, TraceSummary] = {}
    sources: dict[str, list[TraceSource]] = {trace_id: ['console'] for trace_id in whole}
    conflicts = {conflict.trace_id: conflict for conflict in held.conflicts}
    unread: dict[str, tuple[Exception, ...]] = {}
    for summary in scan.traces:
        trace_id = summary.trace_id
        if trace_id in conflicts:
            both = {'sources': ('console', 'file')}
            conflicts[trace_id] = conflicts[trace_id].model_copy(update=both)
            continue
        paths = scan.paths[trace_id]
        stored = [whole[trace_id]] if trace_id in whole else []
        # One file of a trace the database doesn't hold has no copy to agree with, so it is
        # listed from its summary.
        # ponytail: every other file is read in full on each call; cache each merge by the
        # files' stats and the episodes' ids if the list gets slow.
        copies: list[Trace] = []
        if stored or len(paths) > 1:
            copies, errors = _loaded(paths, trace_id, load)
            if errors:
                unread[trace_id] = tuple(errors)
        if not copies:
            if not stored:
                files[trace_id], sources[trace_id] = summary, ['file']
            continue
        places: list[TraceSource] = ['console', 'file'] if stored else ['file']
        try:
            (merged,) = merge_copies([*stored, *copies])
        except ValueError as exc:
            whole.pop(trace_id, None)
            sources.pop(trace_id, None)
            conflicts[trace_id] = TraceConflict(
                trace_id=trace_id,
                reason='copies_disagree',
                episodes=held.episodes.get(trace_id, ()),
                sources=tuple(places),
                detail=str(exc),
            )
        else:
            whole[trace_id], sources[trace_id] = merged, places
    # Ids the database already found colliding still collide with a file's; ids whose
    # copies disagree are left out before this, as the database leaves its own out.
    collided = [c.trace_id for c in held.conflicts if c.reason == 'case_collision']
    for ids, detail in case_collisions([*collided, *whole, *files]):
        for trace_id in ids:
            if trace_id in conflicts:
                conflicts[trace_id] = conflicts[trace_id].model_copy(update={'detail': detail})
                continue
            whole.pop(trace_id, None)
            files.pop(trace_id, None)
            conflicts[trace_id] = TraceConflict(
                trace_id=trace_id,
                reason='case_collision',
                episodes=held.episodes.get(trace_id, ()),
                sources=tuple(sources.pop(trace_id)),
                detail=detail,
            )
    return MergedTraces(
        whole=whole,
        files=files,
        sources=sources,
        conflicts=tuple(conflicts.values()),
        unread=unread,
    )


def whole_traces(
    merged: MergedTraces, scan: TraceScan, load: Callable[[Path], Trace]
) -> tuple[dict[str, Trace], dict[str, Exception]]:
    """Read every trace of *merged* in full, for a caller that needs more than a list row.

    A trace of ``merged.whole`` is returned as merged. One that a single trace file holds
    is read from that file here. A trace with no file that reads in full, or whose file
    holds another trace by now, is left out.

    Args:
        merged: What :func:`merge_sources` made of *scan*.
        scan: The trace files, as *merged* read them.
        load: Read a trace file in full, as :func:`deepgym.traces.load_trace` does.

    Returns:
        The traces by id, those of ``merged.whole`` in its order (the database's first, as
        first stored) and then those one trace file alone holds, oldest first; and, by trace
        id, why a file of each trace left out could not be read as it.
    """
    traces = dict(merged.whole)
    failed: dict[str, Exception] = {}
    for trace_id in merged.files:
        # Several files hold it and the merge read them all: none is read a second time.
        errors: Sequence[Exception] | None = merged.unread.get(trace_id)
        if errors is None:
            # Its one file is the one its summary was read from.
            copies, errors = _loaded(scan.paths[trace_id][:1], trace_id, load)
            if copies:
                traces[trace_id] = copies[0]
                continue
        failed[trace_id] = errors[0]
    return traces, failed


def unreadable_files(scan: TraceScan, merged: MergedTraces, failed: Collection[str]) -> int:
    """Count the trace files left out of a full read of *scan*, each once.

    Args:
        scan: The trace files.
        merged: What :func:`merge_sources` made of *scan*.
        failed: The ids :func:`whole_traces` left out.

    Returns:
        The files the scan could not summarize, those left out of a merge, and the one
        file of each trace in *failed* that the merge had not read.
    """
    in_merges = sum(len(errors) for errors in merged.unread.values())
    return scan.unreadable + in_merges + len(set(failed) - merged.unread.keys())


def _loaded(
    paths: Sequence[Path], trace_id: str, load: Callable[[Path], Trace]
) -> tuple[list[Trace], list[Exception]]:
    """Read in full the files at *paths* that hold copies of the trace *trace_id*.

    Returns:
        The copies, and why each file left out is no copy of the trace (each is logged): it
        could not be read in full, or it holds another trace by now, replaced since the
        scan. The next scan lists that one under its own id.
    """
    copies: list[Trace] = []
    errors: list[Exception] = []
    for path in paths:
        try:
            copy = load(path)
        except TRACE_READ_ERRORS as exc:
            logger.warning('Trace file %s could not be read in full; left out: %s', path, exc)
            errors.append(exc)
            continue
        if copy.trace_id == trace_id:
            copies.append(copy)
            continue
        held = copy.trace_id
        logger.warning('Trace file %s now holds trace %s, not %s; left out', path, held, trace_id)
        errors.append(ValueError(f'the file now holds trace {held}'))
    return copies, errors
