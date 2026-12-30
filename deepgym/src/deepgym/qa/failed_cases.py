"""The cases that an environment's own answers failed, and why, for whoever writes its verifier.

A report says that a control scored 0, not which cases it failed. The list is a file of its own
beside the report, as it can be long, and a report goes into approvals, build records and lists.
"""

from __future__ import annotations

from pathlib import Path

from deepgym.case_text import case_line, written_out
from deepgym.file_writing import write_atomically
from deepgym.models import RunResult
from deepgym.qa.checks import said, solved
from deepgym.qa.report import QAReport
from deepgym.traces.redacted import redact_error

FAILED_CASES = 'Cases that each answer failed, and why'
"""What ``deepgym qa`` prints before the path of the list. It fits a gym that passes too: its wrong
answers have to fail."""
_SAID = 'What the verifier said of each answer'
"""The same if it reported no case at all, as the tests of many Harbor tasks do not."""


def listed_as(report: QAReport) -> str:
    """What ``deepgym qa`` prints before the path of the list for *report*."""
    graded = (run for check in report.checks for run in check.graded.values())
    return FAILED_CASES if any(run.cases for run in graded) else _SAID


def failed_cases(report: QAReport) -> str:
    """List the answers that the checks of *report* graded, each with every case that its first run
    failed, and why, or with what the verifier said if no case ran, as for a diff that does not
    apply. Answers that failed alike stand together. Empty if no answer failed."""
    runs = {name: run for check in report.checks for name, run in check.graded.items()}
    if all(solved(run) and all(case.passed for case in run.cases or ()) for run in runs.values()):
        return ''
    answers: dict[str, list[str]] = {}
    for name, run in runs.items():
        answers.setdefault(told_run(run), []).append(written_out(name))
    gym = written_out(report.environment)
    title = f'{listed_as(report)}, in QA of {gym}.\n'
    listed = (f'{", ".join(names)}: {told}\n' for told, names in answers.items())
    return redact_error('\n'.join([title, *listed]))


def told_run(run: RunResult) -> str:
    """What an answer got in *run*, with every case that it failed, and why."""
    score = f'score {run.score:g}' if run.has_verdict else 'no verdict'
    if not run.cases:
        return f'{score}, no case reported: {written_out(said(run))}'
    failed = [
        f'- {case_line(case, place, written_out)}'
        for place, case in enumerate(run.cases, 1)
        if not case.passed
    ]
    return '\n'.join([f'{score}, {len(failed)} of {len(run.cases)} cases failed', *failed])


def cases_beside(report: Path) -> Path:
    """The file for :func:`write_failed_cases` beside the saved *report*."""
    return report.with_suffix('.cases.txt')


def write_failed_cases(listed: str, report: Path) -> Path | None:
    """Write what :func:`failed_cases` *listed* beside the saved *report* and return where. If that
    is nothing, the file of an earlier run goes: it belongs to a report that is no more."""
    path = cases_beside(report)
    if listed:
        write_atomically(path, listed)
        return path
    path.unlink(missing_ok=True)
    return None
