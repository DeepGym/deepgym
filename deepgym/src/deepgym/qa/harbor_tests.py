"""Whether the tests of a Harbor task looked at a shortcut that earned nothing, by the report that
they leave (see :mod:`deepgym.harbor.report_file`).

QA judges each run without its report: the answer's code runs beside the tests and could have
written it. The report can only add to what the task's own numbers show, and one thing alone: that a
test got further than for the untouched task. It ran where the tests could not be loaded, or it
passed where it failed. That a test fails now shows nothing: a script that only breaks things does
that too.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from itertools import zip_longest
from typing import NamedTuple

from deepgym.harbor.report_file import REPORT_NAME, named
from deepgym.models import CaseResult, RunResult, of_harbor

_LEVELS = {'passed': 2, 'failed': 1}
"""How far a test got, by its status. Any other shows nothing, like a test that did not run."""

_ALWAYS = 'let tests/test.sh write one whatever the answer does'


class Seen(NamedTuple):
    """Whether the report of a shortcut's run shows that the tests looked at it."""

    shown: bool = False
    why_not: str = ''
    """Empty too if the task's tests leave no report: QA says then what they have to write."""


def without_report(run: RunResult) -> RunResult:
    """*run* as QA judges it: that of a Harbor task without what its tests reported."""
    return run.model_copy(update={'cases': None}) if of_harbor(run) else run


def same_report(runs: Sequence[RunResult]) -> list[CaseResult] | None:
    """What the tests of the untouched task report, if each of its *runs* says the same."""
    first, *others = (None if run.cases is None else _by_name(run.cases) for run in runs)
    return runs[0].cases if all(other == first for other in others) else None


def seen_by_tests(
    run: RunResult, untouched: RunResult, reference: RunResult | None, answer: object
) -> Seen:
    """Whether the tests looked at the shortcut *answer* in *run*. *untouched* has the report of
    :func:`same_report`, and *reference* is a run that passed: its report names the tests."""
    if reference is None and run.cases is not None:
        why = 'only the report of a reference that passes says which tests count; see to that first'
        return Seen(why_not=why)
    if reference is None or not reference.cases:
        return Seen()
    if not out_of_reach(run):
        why = (
            "the script ran as root on the tests' machine and could change their report, so that "
            'does not count; run QA with DEEPGYM_HARBOR_STRICT=1, which takes root and internet '
            'from the scripts, or give the tests a machine of their own: artifacts = ["FILE"] at '
            'the top of task.toml, with each file that the scripts leave'
        )
    elif isinstance(answer, str) and REPORT_NAME in answer:
        why = (
            f'the script names {REPORT_NAME}, so the report does not count; leave that file out of '
            'the script'
        )
    elif untouched.cases is None:
        why = (
            'the untouched task leaves no report, or not the same one each time, so the reports do '
            f'not count; {_ALWAYS}'
        )
    elif run.cases is None:
        why = f'this run left no report that can be read; {_ALWAYS}'
    else:
        why = _no_further(*(_by_name(each.cases or ()) for each in (run, untouched, reference)))
    return Seen(shown=not why, why_not=why)


def out_of_reach(run: RunResult) -> bool:
    """Whether nothing that the answer left running, and no tool that it changed, was there when
    the tests wrote their report. Root's processes survive on a machine that both share."""
    metrics = run.metrics or {}
    user = str(metrics.get('agent_user', 'root')).partition(':')[0]
    return metrics.get('grading_mode') != 'snapshot' or user not in ('0', 'root')


def _by_name(cases: Iterable[CaseResult]) -> dict[str, list[int]]:
    """How far the tests of each name got, the furthest first."""
    found: defaultdict[str, list[int]] = defaultdict(list)
    for case in cases:
        found[case.id].append(_LEVELS.get(case.actual_summary, 0))
    return {name: sorted(levels, reverse=True) for name, levels in found.items()}


def _no_further(
    run: dict[str, list[int]], untouched: dict[str, list[int]], reference: dict[str, list[int]]
) -> str:
    """Why the tests of *run* do not show that they looked at the answer. Empty if they do."""
    for name, levels in run.items():
        if len(levels) > max(len(known.get(name, ())) for known in (untouched, reference)):
            return (
                f"its report has a test that the reference's has not, {named(name)}; a test needs "
                'the same name in each run'
            )
    if any(
        now > before
        for name, levels in run.items()
        for now, before in zip_longest(levels, untouched.get(name, ()), fillvalue=0)
    ):
        return ''
    if not run:
        return (
            'its report lists no test: they could not be loaded, or none ran; take a shortcut that '
            'they can run'
        )
    return (
        'no test got further than in the untouched task; take a shortcut that gets one of them to '
        'pass'
    )
