"""After a change of an environment, ``deepgym qa`` says what that did to the answers it keeps."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from deepgym.case_text import some, written_out
from deepgym.cli_answers import answers_place, kept_answers
from deepgym.factory.approval import grading_files
from deepgym.file_writing import write_atomically
from deepgym.qa.answers import failure
from deepgym.qa.control_files import read_controls
from deepgym.qa.marks import (
    Marks,
    asking,
    change,
    cost,
    differing,
    forgotten,
    known_answers,
    marks,
    renewed,
    told,
)
from deepgym.qa.report import REPAIR_CHECK, QACheck, QAReport
from deepgym.registry import environment_dir

_BEFORE = '.marks'
"""Beside the folders of kept answers: the :class:`~deepgym.qa.marks.Marks` that a changed
environment is held against (see :func:`~deepgym.qa.marks.renewed`)."""


_NOT_JUDGED = 'since the change these settled answers only end with an error'
_WAYS_OUT = (
    'Let a case catch them. If that error is what is wrong with them, settle them as wrong again. '
    'If a patch does not fit the code any more, delete it and give a corrected one'
)


def files_of(target: str | Path, answers: Sequence[Path]) -> dict[str, str]:
    """A digest of each file of *target* that its grades can hang on, for :func:`since` after a run.
    Nothing if one of them cannot be read, *target* has no folder, or it has nothing to be held
    against: no kept *answers*, and no marks of the gym that it is a repaired copy of."""
    try:
        folder = target if isinstance(target, Path) else environment_dir(target)
        if folder is None or not (answers or _note(target).exists()):
            return {}
        return grading_files(folder)
    except (OSError, ValueError):  # QA says why a name does not load.
        return {}


def since(
    target: str | Path, held: Mapping[str, str], report: QAReport
) -> tuple[QAReport, list[str]]:
    """Hold *report*, of a run on *target*, against an earlier run by the answers that are kept for
    it, and note what it gave them. Return the report, and what has changed, for whoever repairs the
    verifier: nothing if no file has, or there is nothing to hold it against (see :func:`files_of`).
    If *target* is a repaired copy, its report fails as long as the repair costs something. That of
    any other is inconclusive as long as an answer that a person has settled only ends with an error
    and was judged before. *held* are its files as the run began."""
    try:
        folder = target if isinstance(target, Path) else environment_dir(target)
        if folder is None or report.outage:
            return report, []
        answers, controls = kept_answers(target)[1], read_controls(folder)[0]
    except (OSError, ValueError):  # The report says so, as for a name whose folder is gone.
        return report, []
    place = _note(target)
    if not (answers or place.exists()):
        return report, []
    try:
        files = grading_files(folder)
    except OSError as exc:
        why = f'{exc.filename} is not readable'
        return report, [f'What a change does to the answers stays unknown: {why}']
    if files != held:  # Nobody knows which of the two verifiers graded which answer.
        what = some(differing(held, files))
        return report, [f'Changed while QA ran: {what}. Run it again to see what that did']
    known = known_answers(answers, controls)
    now = marks(report, files, known)
    try:
        before = Marks.model_validate_json(place.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        before = now
    left_open = [control.answer for control in controls if control.kind == 'open']
    did = change(before, now, known, left_open)
    settled = {control.label: control.answer for control in controls if control.settled}
    graded = (run for check in report.checks for run in check.graded.items())
    runs = {name: run for name, run in graded if name in settled}
    asked = [name for name in did.unjudged if name in runs] if did.files else []
    repair = None
    if before.of_original and did.files and (harm := cost(did)):
        repair = QACheck(name=REPAIR_CHECK, status='fail', details='; '.join(harm))
    elif asked:
        named = ', '.join(f'{written_out(name)} ({failure(runs[name])})' for name in asked)
        details = f'{_NOT_JUDGED}: {named}. {_WAYS_OUT}'
        repair = QACheck(name=REPAIR_CHECK, status='inconclusive', details=details)
    if repair:
        report = report.model_copy(update={'checks': [repair, *report.checks]}).redacted()
    after = asking(renewed(before, now, passed=report.passed), [settled[name] for name in asked])
    write_atomically(place, after.model_dump_json())
    return report, told(did) if did.files else []


def hold(target: Path, before: Marks | None) -> None:
    """Let QA of *target*, the repaired copy of a gym, fail until the repair costs nothing by the
    marks *before*, which the gym had. With None nothing more is to be said of that."""
    place = _note(target)
    if before is None:
        place.unlink(missing_ok=True)
        return
    place.parent.mkdir(parents=True, exist_ok=True)
    write_atomically(place, before.model_copy(update={'of_original': True}).model_dump_json())


def settled_again(target: str | Path, answers: Sequence[str]) -> None:
    """Hold *target* no longer to what it gave those of these *answers*, by their texts, that QA has
    asked about: a person has settled them before, and says it again of what becomes of them now."""
    place = _note(target)
    try:
        before = Marks.model_validate_json(place.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return
    write_atomically(place, forgotten(before, answers).model_dump_json())


def _note(target: str | Path) -> Path:
    return answers_place(target) / _BEFORE
