"""Every trace the console reads, one per trace id: the copies its database holds
(``record_episode``) merged with the trace files ``dg.trace`` writes.

One identity rule covers both places. Copies of a trace are merged as
:func:`deepgym.traces.merge_copies` merges them, and what doesn't read as one trace is left
out and reported: copies that disagree, and ids that differ only in case.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from deepgym.console.episode_store import HeldTraces, case_collisions
from deepgym.console.schemas import TraceConflict, TraceSource
from deepgym.console.trace_index import TraceScan
from deepgym.traces import TRACE_READ_ERRORS, Trace, TraceSummary, merge_copies

logger = logging.getLogger(__name__)


class MergedTraces(BaseModel):
    """The traces of the console database and of the traces directory, one per trace id."""

    model_config = ConfigDict(frozen=True)

    whole: dict[str, Trace]
    """Each trace read in full: one the database holds, or that several trace files hold,
    its copies merged."""
    files: dict[str, TraceSummary]
    """Each trace one trace file alone holds, as the index summarized it: its steps unparsed."""
    sources: dict[str, list[TraceSource]]
    """Where the copies of each trace in ``whole`` and ``files`` were read from."""
    conflicts: tuple[TraceConflict, ...]
    """The ids left out of both, the database's own conflicts first."""


def merge_sources(held: HeldTraces, scan: TraceScan, load: Callable[[Path], Trace]) -> MergedTraces:
    """Merge what the console database holds with the trace files, one trace per id.

    A trace with more than one copy (in the database and a file, or in several files) has
    each of its files read in full and every copy merged. A file that doesn't read in full
    is logged and left out of the merge. A file never brings back an id the database
    already left out as a conflict.

    Args:
        held: The database's traces (``EpisodeStore.held_traces``).
        scan: The trace files, narrowed to the same ids as *held* if it was.
        load: Read a trace file in full, as :func:`deepgym.traces.load_trace` does.

    Returns:
        The traces by id, where each was read from, and the ids left out.
    """
    whole = {trace.trace_id: trace for trace in held.traces}
    files: dict[str, TraceSummary] = {}
    sources: dict[str, list[TraceSource]] = {trace_id: ['console'] for trace_id in whole}
    conflicts = {conflict.trace_id: conflict for conflict in held.conflicts}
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
        copies = _loaded(paths, trace_id, load) if stored or len(paths) > 1 else []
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
        whole=whole, files=files, sources=sources, conflicts=tuple(conflicts.values())
    )


def _loaded(paths: Sequence[Path], trace_id: str, load: Callable[[Path], Trace]) -> list[Trace]:
    """Return the copies of the trace *trace_id* in the files at *paths*, each read in full.

    A file that doesn't read in full is logged and left out. A file that holds another
    trace by now, replaced since the scan, is left out without a log: the next scan lists
    it under its own id.
    """
    copies: list[Trace] = []
    for path in paths:
        try:
            copy = load(path)
        except TRACE_READ_ERRORS as exc:
            logger.warning('Trace file %s could not be read in full; left out: %s', path, exc)
            continue
        if copy.trace_id == trace_id:
            copies.append(copy)
    return copies
