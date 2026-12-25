"""The gyms the UI lists: yours. A gym you registered (``deepgym register``, a Harbor import)
is listed from the start. A gym that ships with the library, or a benchmark an import script
copied into the DeepGym folder, is listed once a trace or a run of yours that the UI shows
names it, and so is a gym such a trace or run names that the registry does not hold. A starter
example never is."""

from __future__ import annotations

import threading
from collections.abc import Collection, Sequence
from datetime import datetime
from pathlib import Path

from deepgym.console.leaderboard import recorded_names
from deepgym.console.run_store import RunStore
from deepgym.console.shown import ui_shows_result
from deepgym.console.trace_index import TraceIndex
from deepgym.factory.build_store import load_builds
from deepgym.qa.report import QAReport
from deepgym.registry import entries_among, entry_label, is_example, is_linked, list_environments

one_list = threading.Lock()
"""Held while one of the lists an open page asks for at once is worked out: your gyms, those not
registered, the QA reports. At each question to the disk a thread hands the interpreter to
another, so side by side the lists took up to twice the CPU they take one after another."""


def ran(traces: TraceIndex, runs: RunStore) -> frozenset[str]:
    """Every name a trace or a run the UI shows (:mod:`deepgym.console.shown`) gives its gym:
    the gyms you ran."""
    return frozenset(
        [
            name
            for trace in traces.scan().traces
            if (name := trace.provenance.env.name) and ui_shows_result(trace.result)
        ]
        + [run.environment for run in runs.page({}, 0, None).runs]
    )


def unregistered(ran: Collection[str]) -> list[str]:
    """Those names of the gyms you *ran* that stand for no registry entry
    (:func:`~deepgym.registry.entries_among`), sorted: each a gym run from a folder. A starter
    example's name stands for the example, so an example is never one."""
    entries = entries_among(ran)
    return sorted(name for name in ran if name not in entries)


def is_yours(entry: dict, names: Sequence[str], ran: Collection[str]) -> bool:
    """Whether the UI lists registry *entry*, which records name by *names*
    (:func:`~deepgym.console.leaderboard.recorded_names`), given the names of the gyms you
    *ran*."""
    return not is_example(entry) and (is_linked(entry) or any(name in ran for name in names))


def built(directory: Path) -> frozenset[tuple[str, datetime]]:
    """The QA reports the builds in *directory* saved, each by the gym it names and when it was
    written. ``deepgym build`` saves its gate's report on the gym it made by the gym's folder
    name alone, as ``deepgym qa NAME`` would, and the build's record keeps that report."""
    return frozenset(
        (record.report.environment, record.report.created_at)
        for record in load_builds(directory)
        if record.report is not None
    )


def listed_reports(
    reports: Sequence[QAReport], ran: Collection[str], built: Collection[tuple[str, datetime]]
) -> list[QAReport]:
    """Those of *reports* the UI lists, in their order: one a build of yours saved
    (:func:`built`), whatever its gym is named; a registered gym's when the UI lists the gym;
    another's when it tested a folder of yours, or you *ran* the gym."""
    # What each report tested: a folder's report keeps its folder, as `deepgym qa FOLDER` names
    # it after the folder alone; a registered gym's, its name.
    tested = [report.folder or report.environment for report in reports]
    entries = entries_among(tested)
    names = recorded_names([entry_label(entry) for entry in list_environments()])

    def listed(report: QAReport, target: str) -> bool:
        if (report.environment, report.created_at) in built:
            return True
        if (entry := entries.get(target)) is not None:
            return is_yours(entry, names[entry_label(entry)], ran)
        return report.folder is not None or report.environment in ran

    return [report for report, target in zip(reports, tested) if listed(report, target)]
