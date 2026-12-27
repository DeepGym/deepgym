"""The report that a Harbor task's tests can leave beside the reward: which test failed, and why.

It is only told. The score is the reward file's alone, and whatever the report holds, the reward
comes through: it is printed first, and read again by itself if the rest gets lost.
"""

from __future__ import annotations

import shlex
from typing import NamedTuple

from deepgym.harbor.reward_file import read_reward_command
from deepgym.json_reading import read_json
from deepgym.models import SCORE_TOLERANCE, CaseResult
from deepgym.sandboxes import ExecResult
from deepgym.session import SandboxBackend, _standalone

REPORT_NAME = 'ctrf.json'
"""As the tests of Harbor's own templates call it: ``pytest --ctrf /logs/verifier/ctrf.json``."""
_READ_S = 15
_NAME = 200
_MARK = 'deepgym: the report of the tests'
"""The line between the two. In a reward file it would only end that file's own reward."""


class Report(NamedTuple):
    """What the tests reported: a case for each test that ran, None without a report."""

    cases: list[CaseResult] | None = None
    problem: str = ''
    """Why a report that is there was not read."""


def read_left(backend: SandboxBackend, directory: str) -> tuple[ExecResult, Report]:
    """What :func:`~deepgym.harbor.reward_file.read_reward_command` prints of *directory*, and the
    report that the tests left there."""
    read = backend.exec_trusted(_read_left_command(directory), timeout=60)
    reward, found, said = read.output.partition(f'\n{_MARK}\n')
    if not found:
        return backend.exec_trusted(read_reward_command(directory), timeout=60), Report()
    return read._replace(output=reward), _report(said)


def look_for_reward(backend: SandboxBackend, directory: str) -> tuple[bool | None, Report]:
    """Whether tests that ended abnormally left a reward file, None if the sandbox no longer says
    so, and their report. Their 0 stands whatever this look ends in."""
    try:
        listing, report = read_left(backend, directory)
    except Exception:  # some providers' clients raise their own
        return None, Report()
    said = listing.output.strip()
    return said != 'none' if said else None, report


def with_remark(details: str, report: Report, score: float) -> str:
    """*details*, and a line on a report that was not read or does not fit the *score*."""
    return '\n'.join(filter(None, (details, _remark(report, score))))


def _read_left_command(directory: str) -> str:
    """Shell that prints the reward file, :data:`_MARK`, and what the report's reader says if there
    is a report. It exits with the code of the first."""
    path = f'{directory}/{REPORT_NAME}'
    at, reader = shlex.quote(path), _standalone('harbor/report_reader.py', path)
    return (
        f'( {read_reward_command(directory)} ) 2>&1; code=$?; printf "\\n{_MARK}\\n"; '
        f'if [ -e {at} ] || [ -L {at} ]; then '
        f"timeout -k 1 {_READ_S} {reader} 2>/dev/null || echo '{{}}'; fi; exit $code"
    )


def _report(said: str) -> Report:
    """The report as its reader printed it."""
    if not said.strip():
        return Report()
    try:
        told = read_json(said)
        if problem := told.get('problem'):
            return Report(problem=problem)
        return Report([_case(*test) for test in told['tests']])
    except (ValueError, KeyError, TypeError, AttributeError):  # its reader was stopped, say
        return Report(problem='it could not be read')


def named(test: str) -> str:
    """The name of a *test* for a sentence, of a long one the start."""
    return repr(test if len(test) <= _NAME else f'{test[:_NAME]}...')


def _case(name: str, status: str, reason: str) -> CaseResult:
    """A test as a case. Its status is what was seen of it, so a failed one is no crash."""
    passed = status == 'passed'
    return CaseResult(
        id=name, passed=passed, score=float(passed), actual_summary=status, error=reason or None
    )


def _remark(report: Report, score: float) -> str:
    if report.problem:
        return f"The tests' report, {REPORT_NAME}, is not shown: {report.problem}."
    if report.cases is None:
        return ''
    failed = [case for case in report.cases if not case.passed]
    solved = score >= 1 - SCORE_TOLERANCE
    if solved and failed:
        return (
            f"{len(failed)} of {len(report.cases)} tests failed in the tests' report, first "
            f'{named(failed[0].id)}. The task gives full marks all the same.'
        )
    if solved or failed:
        return ''
    if not report.cases:
        return "The tests' report lists no test: they could not be loaded, or none ran."
    passed = f'{len(report.cases)} of {len(report.cases)} passed'
    return (
        f"No test failed in the tests' report, {passed}. The lower reward has another reason: look "
        'in tests/test.sh.'
    )
