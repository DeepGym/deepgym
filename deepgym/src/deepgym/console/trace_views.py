"""What the console shows of traces: list rows and pages, and whole traces to inspect.

The list comes from the shared :class:`~deepgym.console.trace_index.TraceIndex`; one trace
is loaded in full from the file the index found for it.
"""

from __future__ import annotations

import base64
import threading
from collections.abc import Callable
from pathlib import Path

from deepgym.console.db import verdict_columns
from deepgym.console.schemas import Grade, TraceFacets, TraceFilePage, TraceFilters, TraceRow
from deepgym.console.trace_index import TraceScan
from deepgym.models import Observation, RunResult
from deepgym.traces import Trace, TraceSummary, load_trace


def grade(result: RunResult) -> Grade:
    """Return how the console shows *result*: no score or pass without a verdict."""
    score, passed, error_type = verdict_columns(result)
    return Grade(has_verdict=result.has_verdict, score=score, passed=passed, error_type=error_type)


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
        verdict='no_verdict' if not graded.has_verdict else 'pass' if graded.passed else 'fail',
        error=summary.error,
        steps=summary.steps,
        duration_ms=None
        if finished is None
        else (finished - provenance.started_at).total_seconds() * 1000,
        started_at=provenance.started_at,
        finished_at=finished,
    )


def trace_page(
    scan: TraceScan, filters: TraceFilters, offset: int, limit: int | None
) -> TraceFilePage:
    """Return one page of the matching traces, newest first, with the total and every facet.

    Args:
        scan: The traces directory as the index last read it.
        filters: Which traces to keep.
        offset: How many of the newest matching traces to skip.
        limit: Most traces to return; None returns every one after *offset*.

    Returns:
        The page, the matching total, each filter's values across all traces, and how many
        trace files could not be read.
    """
    rows = [trace_row(summary) for summary in reversed(scan.traces)]
    matching = [row for row in rows if filters.matches(row)]
    end = None if limit is None else offset + limit
    return TraceFilePage(
        traces=matching[offset:end],
        total=len(matching),
        facets=TraceFacets(
            environments=sorted({row.environment for row in rows if row.environment}),
            agents=sorted({row.agent for row in rows}),
            models=sorted({row.model for row in rows if row.model}),
        ),
        unreadable=scan.unreadable,
    )


def summary_of(trace: Trace) -> TraceSummary:
    """Return what the index would read of *trace*'s file."""
    return TraceSummary(
        trace_id=trace.trace_id,
        provenance=trace.provenance,
        steps=len(trace.steps),
        result=trace.result,
        error=trace.error,
        finished_at=trace.finished_at,
    )


class TraceFiles:
    """Load trace files, keeping the last one loaded until its file changes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last: tuple[tuple[Path, int, int], Trace] | None = None

    def load(self, path: Path) -> Trace:
        """Load the trace file at *path*; fetching each screenshot of one trace reads it once.

        Returns:
            The trace, incomplete if it was never scored.

        Raises:
            DeepGymError: Or another of ``TRACE_READ_ERRORS``, for a file that isn't a whole
                trace or can't be read.
        """
        stat = path.stat()
        key = (path, stat.st_mtime_ns, stat.st_size)
        # ponytail: one lock, one cached trace; per-trace entries if many people inspect at once.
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
    return base64.b64decode(observation.screenshot, validate=True)
