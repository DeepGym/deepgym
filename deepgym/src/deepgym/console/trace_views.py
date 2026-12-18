"""What the console shows of traces: list rows and pages, and whole traces to inspect.

Trace files are listed from the shared :class:`~deepgym.console.trace_index.TraceIndex` and
one is loaded in full from the file the index found for it; the console database's traces
come whole from the episode store. :mod:`~deepgym.console.trace_source` merges the two.
The attempts list (:mod:`~deepgym.console.attempts`) orders its rows and builds its facets
with the same helpers.
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar, get_args

from deepgym.console.db import verdict_columns
from deepgym.console.schemas import (
    AttemptRow,
    Grade,
    JobRef,
    TraceFacets,
    TraceFilePage,
    TraceFilters,
    TraceListRow,
    TraceRow,
    TraceSort,
    TraceSource,
    TraceVerdict,
)
from deepgym.console.security import TOKEN_HEADER
from deepgym.console.shown import ui_shows_result
from deepgym.console.trace_index import TraceScan
from deepgym.console.trace_source import MergedTraces
from deepgym.models import Observation, RunResult, decode_screenshot
from deepgym.traces import Trace, TraceSummary, load_trace

# Headers of a screenshot served by trace step or episode frame. DeepGym never changes one
# once it is recorded, so a browser may reuse its copy for a year, the usual way to say for
# good, and stops asking for the same PNG. Vary: only for a request that carries the same
# launch token, so only within one run of the server unless the user set the token.
# private: no shared cache stores one.
SCREENSHOT_HEADERS = {
    'Cache-Control': 'private, max-age=31536000, immutable',
    'Vary': TOKEN_HEADER,
}


def grade(result: RunResult) -> Grade:
    """Return how the console shows *result*: no score or pass without a verdict."""
    score, passed, error_type = verdict_columns(result)
    return Grade(has_verdict=result.has_verdict, score=score, passed=passed, error_type=error_type)


def verdict_of(graded: Grade) -> TraceVerdict:
    """Return the verdict a list filters *graded* on: no_verdict unless something judged it."""
    return 'no_verdict' if not graded.has_verdict else 'pass' if graded.passed else 'fail'


def trace_row(summary: TraceSummary) -> TraceRow:
    """Return the traces-table row of *summary*."""
    provenance = summary.provenance
    graded = Grade(has_verdict=False) if summary.result is None else grade(summary.result)
    finished = summary.finished_at
    return TraceRow(
        **graded.model_dump(),
        id=summary.trace_id,
        environment=provenance.env.name,
        agent=provenance.agent.name,
        model=provenance.agent.model,
        provider=provenance.provider,
        status='incomplete' if summary.result is None else 'complete',
        verdict=verdict_of(graded),
        error=summary.error,
        steps=summary.steps if summary.cli_turns is None else summary.cli_turns,
        duration_ms=None
        if finished is None
        else (finished - provenance.started_at).total_seconds() * 1000,
        started_at=provenance.started_at,
        finished_at=finished,
    )


def trace_page(
    scan: TraceScan, filters: TraceFilters, offset: int, limit: int | None
) -> TraceFilePage:
    """Return one page of the matching traces the UI shows, newest first, with the total and
    every facet.

    Args:
        scan: The traces directory as the index last read it.
        filters: Which traces to keep.
        offset: How many of the newest matching traces to skip.
        limit: Most traces to return; None returns every one after *offset*.

    Returns:
        The page, the matching total, each filter's values across all traces, and how many
        trace files could not be read.
    """
    rows = [
        trace_row(summary) for summary in reversed(scan.traces) if ui_shows_result(summary.result)
    ]
    matching = [row for row in rows if filters.matches(row)]
    end = None if limit is None else offset + limit
    return TraceFilePage(
        traces=matching[offset:end],
        total=len(matching),
        facets=facets_of(rows),
        unreadable=scan.unreadable,
    )


def count_each(literal: object, values: Iterable[str]) -> dict[str, int]:
    """Count *values* per member of *literal*, a ``Literal`` of strings; one none has is 0."""
    counts = Counter(values)
    return {member: counts[member] for member in get_args(literal)}


def facets_of(rows: Sequence[TraceRow] | Sequence[AttemptRow]) -> TraceFacets:
    """Every environment, agent and model *rows* name, sorted, and how many have each verdict."""
    return TraceFacets(
        environments=sorted({row.environment for row in rows if row.environment}),
        agents=sorted({row.agent for row in rows if row.agent}),
        models=sorted({row.model for row in rows if row.model}),
        verdicts=count_each(TraceVerdict, (row.verdict for row in rows)),
    )


@dataclass(frozen=True)
class Titles:
    """What a trace's title is read from (see :attr:`TraceListRow.title`)."""

    gyms: Mapping[str, str]
    """Each registered environment's title, by each name records use for it."""
    episodes: Mapping[str, str]
    """The environment name given to the last console episode recorded from each trace,
    by trace id (``EpisodeStore.environments_of``)."""

    def of(self, trace_id: str, recorded: str | None) -> str:
        """The title of trace *trace_id*, recorded as of environment *recorded*."""
        recorded = recorded or ''
        return self.gyms.get(recorded) or self.episodes.get(trace_id) or recorded


def console_row(
    trace: Trace, sources: list[TraceSource], title: str, job: JobRef | None
) -> TraceListRow:
    """Return the ``/api/traces`` row of a whole *trace*, with its usage and cost totals, its
    *title* and the *job* whose episode was written to it, if one was."""
    env = trace.provenance.env
    return TraceListRow(
        **trace_row(TraceSummary.of(trace)).model_dump(),
        trace_id=trace.trace_id,
        env_name=env.name,
        title=title,
        env_variant=env.variant,
        usage=trace.usage,
        cost_usd=trace.cost_usd,
        usage_complete=trace.usage_complete,
        sources=sources,
        job=job,
    )


def file_row(summary: TraceSummary, title: str, job: JobRef | None) -> TraceListRow:
    """Return the ``/api/traces`` row of a trace file's *summary*, with its *title* and the
    *job* whose episode was written to it, if one was: no usage, which only the steps it
    never parses hold."""
    env = summary.provenance.env
    return TraceListRow(
        **trace_row(summary).model_dump(),
        trace_id=summary.trace_id,
        env_name=env.name,
        title=title,
        env_variant=env.variant,
        sources=['file'],
        job=job,
    )


def listed_rows(
    merged: MergedTraces, titles: Titles, jobs: Mapping[str, JobRef]
) -> list[TraceListRow]:
    """Return one ``/api/traces`` row per trace of *merged*, newest first, each with its
    title read from *titles* and its job.

    A trace read in full (one the console database holds, or that several trace files hold)
    is the row of its merged copies, so the list shows what the trace's detail shows; one a
    single trace file alone holds is the row of its summary.

    Args:
        merged: The traces to list.
        titles: What each trace's title is read from.
        jobs: The job of each trace a job episode was written to, by trace id
            (``JobStore.jobs_by_trace``).
    """
    rows = [
        *(
            console_row(
                trace,
                merged.sources[trace_id],
                titles.of(trace_id, trace.provenance.env.name),
                jobs.get(trace_id),
            )
            for trace_id, trace in merged.whole.items()
        ),
        *(
            file_row(summary, titles.of(trace_id, summary.provenance.env.name), jobs.get(trace_id))
            for trace_id, summary in merged.files.items()
        ),
    ]
    return sorted(rows, key=lambda row: (row.started_at, row.trace_id), reverse=True)


_Row = TypeVar('_Row', TraceListRow, AttemptRow)

# What each order but the two by start time ranks a row on, and -1 where the most comes first.
_RANKS: dict[TraceSort, tuple[Callable[[TraceListRow | AttemptRow], float | None], int]] = {
    'score-high': (lambda row: row.score, -1),
    'score-low': (lambda row: row.score, 1),
    'steps': (lambda row: row.steps, -1),
    'longest': (lambda row: row.duration_ms, -1),
}


def sorted_rows(rows: Sequence[_Row], sort: TraceSort) -> list[_Row]:
    """Return *rows*, which are newest first, in the order *sort* names.

    Rows that tie keep newest first. A row without the number it is ranked on (no score
    until judged, no duration while running) comes after every row that has one, newest
    first, so it never ranks as a 0.
    """
    if sort == 'newest':
        return list(rows)
    if sort == 'oldest':
        return list(reversed(rows))
    value, sign = _RANKS[sort]
    # The sort is stable, so rows that tie and rows with no number stay as they came.
    return sorted(rows, key=lambda row: (value(row) is None, sign * (value(row) or 0)))


class TraceFiles:
    """Load trace files, keeping the last one loaded until its file changes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last: tuple[tuple[Path, int, int], Trace] | None = None

    def load(self, path: Path) -> Trace:
        """Load the trace file at *path*, kept until another file is loaded: fetching each
        screenshot of a trace in one file reads it once.

        Returns:
            The trace, incomplete if it was never scored.

        Raises:
            DeepGymError: Or another of ``TRACE_READ_ERRORS``, for a file that isn't a whole
                trace or can't be read.
        """
        stat = path.stat()
        key = (path, stat.st_mtime_ns, stat.st_size)
        # ponytail: one lock, one cached trace; per-file entries if many people inspect at
        # once, or to keep every file of a trace that several files hold.
        with self._lock:
            if self._last is None or self._last[0] != key:
                self._last = (key, load_trace(path))
            return self._last[1]


def with_screenshot_urls(trace: Trace, url: Callable[[int], str]) -> Trace:
    """Return *trace* with each screenshot replaced by ``url(index)``, the URL that serves it.

    Index 0 is the initial observation's screenshot; a step's index is the screenshot of
    the observation that step produced.
    """

    def swap(observation: Observation | None, index: int) -> Observation | None:
        if observation is None or observation.screenshot is None:
            return observation
        return observation.model_copy(update={'screenshot': url(index)})

    steps = tuple(
        step.model_copy(update={'observation': swap(step.observation, step.index)})
        for step in trace.steps
    )
    initial = swap(trace.initial_observation, 0)
    return trace.model_copy(update={'initial_observation': initial, 'steps': steps})


def screenshot(trace: Trace, index: int) -> bytes | None:
    """Return the PNG at *index* (0: the initial observation, else what that step produced).

    Returns:
        The decoded PNG, or None if that observation doesn't exist or has no screenshot.

    Raises:
        binascii.Error: If the screenshot isn't valid base64.
    """
    if index == 0:
        observation = trace.initial_observation
    else:
        observation = trace.steps[index - 1].observation if index <= len(trace.steps) else None
    if observation is None or observation.screenshot is None:
        return None
    return decode_screenshot(observation.screenshot)
