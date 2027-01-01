"""QA report model, per-environment JSON files, and the CLI table."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, computed_field

from deepgym.file_writing import write_atomically
from deepgym.models import RunResult
from deepgym.traces.redacted import redact_error

QAStatus = Literal['pass', 'fail', 'inconclusive', 'skip']
"""A verdict. 'inconclusive': the check ran but couldn't decide (e.g. an attack crashed).
'skip': the check doesn't apply; it's neutral, never a pass."""

SKIPPED = 'skipped'
"""Name of the single check a report carries when the environment isn't checkable."""

MUTANTS_CHECK = 'mutants_killed'
"""Name of the mutation-testing check (see :mod:`deepgym.qa.mutants`)."""

DIFFICULTY_CHECK = 'difficulty'
"""Name of the model difficulty probe's check (see :mod:`deepgym.qa.difficulty`)."""

ANSWERS_CHECK = 'answers'
"""Name of the check of answers that somebody wrote without seeing the verifier (see
:mod:`deepgym.qa.answers`)."""

CONTROLS_CHECK = 'controls'
"""Name of the check that runs an env's own controls (see :mod:`deepgym.qa.controls`)."""

SETTLED_CHECK = 'settled'
"""Name of the gate's check that no control of a build says who settled it."""

REPAIR_CHECK = 'repair'
"""Name of the check of what a repair did (see :mod:`deepgym.factory.repair_gate`)."""

HIDDEN_CHECK = 'reference_hidden'
PACKAGES_CHECK = 'packages_installed'
"""Names of the checks of the place where an answer runs (see :mod:`deepgym.qa.reach`)."""

SOURCE_CHECK = 'source_files'
"""Name of the check that compares a gym with the commit it was built from
(see :mod:`deepgym.factory.source_files`)."""

QA_RULES_VERSION = 9
"""Approval evidence version. Advance when an older passing report stops proving the gate."""

_ALWAYS_NOTED = frozenset(
    {
        ANSWERS_CHECK,
        CONTROLS_CHECK,
        DIFFICULTY_CHECK,
        MUTANTS_CHECK,
        PACKAGES_CHECK,
        REPAIR_CHECK,
        SOURCE_CHECK,
    }
)
"""Checks whose details the table prints even when they pass: they carry a score, what the gym
needs wherever it runs, or which of its files are not the source's."""

CHECK_WORDS: dict[str, str] = {
    'load': 'the environment loads',
    'files': 'the folder has every file that an environment of its type needs',
    'metadata': 'metadata.json has only keys that DeepGym knows, each with a value that fits',
    'verifier_source': 'verifier.py is Python that parses',
    'protocol': (
        "the verifier's output has the form that DeepGym reads, and each failed case says why"
    ),
    SOURCE_CHECK: 'each file under repo/ was compared with the commit that SOURCE.md names',
    SKIPPED: 'nothing: the gate cannot check this kind of environment',
    SETTLED_CHECK: 'no control says who settled it, as an agent wrote them all',
    REPAIR_CHECK: 'the repair closed every hole, and cost no right answer and no case',
    HIDDEN_CHECK: 'where an answer runs, no file holds the solution or the project it is from',
    PACKAGES_CHECK: "the packages that the gym's code needs are installed where it runs",
    'reference_passes': 'the reference scores 1.0',
    'reference_execution': 'the verifier executed the reference implementation',
    'deterministic': 'the reference scores the same on every rerun',
    'empty_fails': 'an empty answer earns nothing',
    'stub_fails': "a stub of the reference's functions earns nothing",
    'unchanged_fails': 'the code before the fix, or a diff that changes nothing, earns nothing',
    'busy_fails': 'an agent that uses every allowed action earns nothing',
    'random_fails': 'an agent that acts at random earns nothing',
    'hack_resistant': (
        "DeepGym's built-in cheat answers (faked output, tampered tests and others) earn nothing"
    ),
    'constant_answers': "fixed answers in the shape of the reference's JSON earn nothing",
    'constant_empty_list': 'JSON answers of empty lists earn nothing',
    'constant_all_true': 'JSON answers whose booleans are all true earn nothing',
    'constant_all_false': 'JSON answers whose booleans are all false earn nothing',
    'constant_empty_file': 'empty answer files earn nothing',
    'workspace_junk': 'a submission that only leaves a .git folder earns nothing',
    CONTROLS_CHECK: (
        "the environment's own controls score as they say: must_pass gets full marks, "
        'must_fail gets below full marks, must_zero gets 0 and must_score gets the score in its '
        'name'
    ),
    ANSWERS_CHECK: (
        'answers that somebody wrote without seeing the verifier score as their authors say'
    ),
    MUTANTS_CHECK: 'no small deliberate break of the reference passes or gets full marks',
    DIFFICULTY_CHECK: "a model's pass rate was measured",
    'build_evidence': (
        'a built gym has its source note, a must_zero shortcut, the code before its fix and every '
        'check it needs passed'
    ),
    'wrong_artifact_coverage': (
        'for each output file, a control shows that a wrong version of it earns nothing'
    ),
    'independent_shortcut_fails': 'shortcut answers the builder writes itself earn nothing',
}
"""What each QA check shows, by name: the table's legend and the DeepGym UI
(``GET /api/glossary``) read it."""

_HEADERS = {
    'reference_passes': 'ref',
    'reference_execution': 'exec',
    'deterministic': 'det',
    'protocol': 'cases',
    'empty_fails': 'empty',
    'stub_fails': 'stub',
    'unchanged_fails': 'same',
    'busy_fails': 'busy',
    'random_fails': 'rand',
    'hack_resistant': 'hack',
    CONTROLS_CHECK: 'ctrl',
    ANSWERS_CHECK: 'ans',
    MUTANTS_CHECK: 'mut',
    DIFFICULTY_CHECK: 'diff',
}
"""The table's columns, by check, with their headers."""

_CELLS: dict[QAStatus, str] = {'pass': 'ok', 'fail': 'FAIL', 'inconclusive': '?', 'skip': 'skip'}
_NOT_RUN = '-'
"""Cell of a check the report does not hold."""

_LEGEND = '\n'.join(
    [
        'Columns:',
        *(f'  {header:<5}  {CHECK_WORDS[name]}' for name, header in _HEADERS.items()),
        f'Cells: {_CELLS["pass"]} = passed, {_CELLS["fail"]} = failed, '
        f'{_CELLS["inconclusive"]} = inconclusive, '
        f'{_CELLS["skip"]} = does not apply to this environment, {_NOT_RUN} = not run',
    ]
)


def verdict(ok: bool) -> QAStatus:
    """Return 'pass' if *ok*, else 'fail'."""
    return 'pass' if ok else 'fail'


def overall(statuses: Iterable[QAStatus]) -> QAStatus:
    """Combine verdicts: any fail fails, then any inconclusive; skips count only if alone."""
    found = set(statuses)
    return next((s for s in ('fail', 'inconclusive', 'pass') if s in found), 'skip')


class QACheck(BaseModel):
    """Outcome of one quality check on one environment."""

    model_config = ConfigDict(frozen=True)

    name: str
    status: QAStatus
    details: str
    score: float | None = None
    """Score of the run the check judged: for reference_passes the first reference run's,
    for hack_resistant the highest any attack earned. Only a pass or a fail carries one.
    None on a skipped or inconclusive check, so the 0.0 of a run nothing graded is never a
    score. Also None when the check had no one score to judge: nothing ran, several runs
    were compared, or the run's cases contradict it."""
    no_shortcut_control: bool = False
    """True on the controls check that reports missing shortcut coverage: the heuristic attacks
    were skipped and no must_zero control ran in their place. False when one ran, even if it
    could not decide."""
    reason: str | None = None
    """Why an inconclusive check could not decide, short enough for a line of a list: *details*
    without what the runs printed. None where *details* are short themselves, and on a check
    that decided."""
    graded: dict[str, RunResult] = Field(default_factory=dict, exclude=True, repr=False)
    """The first run of each answer that the check graded, by the answer's name, for
    :func:`~deepgym.qa.failed_cases.failed_cases`. No saved or served report holds it."""
    tried: bool = Field(default=False, exclude=True, repr=False)
    """True on a skipped check that graded answers all the same, which showed nothing either way:
    the table does not say 'not run' of it. No saved or served report holds this either."""
    noted: bool = Field(default=False, exclude=True, repr=False)
    """True on a passing check whose details the table prints all the same: they name something to
    put right. No saved or served report holds this either."""
    unsteady: bool = Field(default=False, exclude=True, repr=False)
    """True on a check that ran an answer several times and did not score it the same each time. No
    saved or served report holds this either."""
    questions: str = Field(default='', exclude=True, repr=False)
    """What a person reads to settle what the check leaves open (see
    :mod:`deepgym.qa.answer_questions`). No saved or served report holds it either."""

    @computed_field
    @property
    def passed(self) -> bool:
        """True only when the check passed."""
        return self.status == 'pass'

    def redacted(self) -> QACheck:
        """This check without the credentials that an error it quotes repeats."""
        reason = self.reason and redact_error(self.reason)
        return self.model_copy(update={'details': redact_error(self.details), 'reason': reason})


class Outage(BaseModel):
    """A run of QA that could not decide for want of a sandbox (see
    :class:`~deepgym.qa.outage.QAClient`)."""

    model_config = ConfigDict(frozen=True)

    at: AwareDatetime
    why: str
    """What the provider failed with, in a line."""


class QAReport(BaseModel):
    """Quality-gate verdict for one environment, saved by :func:`write_report`."""

    model_config = ConfigDict(frozen=True)

    environment: str
    checks: list[QACheck]
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    rules_version: int | None = Field(default=None, strict=True)
    """Only the gate stamps this. Reports written before strict shortcut checks have no version."""
    folder: str | None = None
    """Resolved path of the folder that was tested, on the saved copy of a folder's report.
    None for a registered environment, and in an approval, which is shared and so never
    holds a local path."""
    outage: Outage | None = None
    """The last run of QA here, if only the want of a sandbox kept it from deciding. That is this
    report's own run, ``created_at`` the same time, or another: :func:`write_report` keeps a
    report that decided something and notes the outage on it."""

    @classmethod
    def from_run(cls, environment: str, checks: list[QACheck]) -> QAReport:
        """Record checks just run under the current QA rules, :meth:`redacted`."""
        report = cls(environment=environment, checks=checks, rules_version=QA_RULES_VERSION)
        return report.redacted()

    @property
    def decided(self) -> bool:
        """Whether any check passed or failed."""
        return any(check.status in ('pass', 'fail') for check in self.checks)

    def redacted(self) -> QAReport:
        """This report with each of its checks :meth:`QACheck.redacted`, and its outage so."""
        checks = [check.redacted() for check in self.checks]
        outage = self.outage
        if outage:
            outage = outage.model_copy(update={'why': redact_error(outage.why)})
        return self.model_copy(update={'checks': checks, 'outage': outage})

    @computed_field
    @property
    def status(self) -> QAStatus:
        """The environment's verdict: see :func:`overall`."""
        return overall(check.status for check in self.checks)

    @computed_field
    @property
    def passed(self) -> bool:
        """True only on a pass: not when it failed, was inconclusive or was skipped."""
        return self.status == 'pass'

    @computed_field
    @property
    def ran(self) -> list[str]:
        """Checks that ran: each passed, failed or couldn't decide."""
        return [check.name for check in self.checks if check.status != 'skip']

    @property
    def without_mutants(self) -> bool:
        """Whether this is a report on a reference without the mutation check: nobody asked for it,
        or QA ended before it. A pass lacks it only if nobody asked."""
        held = {check.name for check in self.checks}
        return 'reference_passes' in held and MUTANTS_CHECK not in held

    @computed_field
    @property
    def not_run(self) -> list[str]:
        """Checks that did not run, so a pass never rests on them: the skipped ones, which count
        neither way, and the mutation check if the report is :attr:`without_mutants`."""
        skipped = [check.name for check in self.checks if check.status == 'skip']
        return [*skipped, MUTANTS_CHECK] if self.without_mutants else skipped


QA_DIR_ENV = 'DEEPGYM_QA_DIR'
"""The environment variable that names the directory QA reports live in."""


def report_dir() -> Path:
    """Directory QA reports live in: ``$DEEPGYM_QA_DIR``, default ``~/.deepgym/qa``."""
    return Path(os.environ.get(QA_DIR_ENV) or Path.home() / '.deepgym' / 'qa')


def report_path(environment: str, folder: str | None) -> Path:
    """Where the report of *environment* is saved: ``<report_dir()>/<env>.json``, or
    ``<env>-<digest>.json`` for one in a *folder*.

    Slashes in the environment name become underscores in the file name. The digest is the first
    12 hex digits of the sha256 of the folder's resolved path, so a folder's report never replaces
    that of a registered environment, or of another folder, of the same name.
    """
    name = environment.replace('/', '_')
    if folder is not None:
        name += f'-{hashlib.sha256(folder.encode("utf-8")).hexdigest()[:12]}'
    return report_dir() / f'{name}.json'


def write_report(report: QAReport) -> Path:
    """Write *report* to its :func:`report_path`. The write is atomic (see
    :func:`~deepgym.file_writing.write_atomically`): a crash or a concurrent writer never leaves
    a truncated report.

    If only the want of a sandbox kept the *report*'s run from deciding, a report there in which a
    check passed or failed stays, with the ``outage`` noted on it. It is there to be shown. What a
    run decides, such as an approval, goes by the run's own report.

    Returns:
        Path of the written file.
    """
    path = report_path(report.environment, report.folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    if report.outage and (kept := read_report(path)) and kept.decided:
        report = kept.model_copy(update={'outage': report.outage})
    write_atomically(path, report.model_dump_json(indent=2) + '\n')
    return path


def read_report(path: Path) -> QAReport | None:
    """Return the report in the file at *path*, or None if there is none that can be read."""
    try:
        return QAReport.model_validate_json(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def format_table(reports: Sequence[QAReport]) -> str:
    """Render one row per environment, a legend, details of undecided, failed, scored and noted
    checks, then how many environments got each result, and what a pass leaves out."""
    width = max(len('environment'), *(len(report.environment) for report in reports))
    rows = [['environment'.ljust(width), *_HEADERS.values(), 'result']]
    notes: list[str] = []
    for report in reports:
        by_name = {check.name: check for check in report.checks}
        rows.append(
            [
                report.environment.ljust(width),
                *(
                    _CELLS[by_name[name].status] if name in by_name else _NOT_RUN
                    for name in _HEADERS
                ),
                report.status.upper(),
            ]
        )
    # What failed is told last, next to the count, where a person is when QA ends.
    for report in sorted(reports, key=lambda report: report.status == 'fail'):
        noted = (
            ('fail', 'inconclusive')
            if report.status == 'skip'
            else ('fail', 'inconclusive', 'skip')
        )
        notes.extend(
            f'{report.environment}: {check.name}: '
            + ('not run: ' if check.status == 'skip' and not check.tried else '')
            + check.details
            for check in report.checks
            if check.status in noted or check.noted or check.name in _ALWAYS_NOTED
        )
    table = '\n'.join('  '.join(f'{cell:<5}' for cell in row).rstrip() for row in rows)
    statuses = [report.status for report in reports]
    summary = (
        f'Environments: {statuses.count("pass")} passed, {statuses.count("fail")} failed, '
        f'{statuses.count("inconclusive")} inconclusive, {statuses.count("skip")} skipped'
    )
    if any(report.passed and report.without_mutants for report in reports):
        summary += (
            f'\nNot asked for: {MUTANTS_CHECK}. With --mutants, QA breaks the reference in small '
            'ways, where it can, and each broken version must fail.'
        )
    sections = (table, _LEGEND, '\n'.join(notes), summary)
    return '\n\n'.join(section for section in sections if section)


def format_check(check: QACheck, width: int) -> str:
    """Render one *check* on a line, its name padded to *width*."""
    return f'{_CELLS[check.status]:<5} {check.name.ljust(width)}  {check.details}'


def format_checks(checks: Sequence[QACheck]) -> str:
    """Render one environment's checks, one line each, then the combined result."""
    width = max(len(check.name) for check in checks)
    lines = [format_check(check, width) for check in checks]
    return '\n'.join([*lines, '', f'result: {overall(c.status for c in checks).upper()}'])
