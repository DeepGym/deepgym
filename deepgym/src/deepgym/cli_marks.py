"""After a change of an environment, ``deepgym qa`` says what that did to the answers it keeps."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path, PurePosixPath

from deepgym.case_text import some
from deepgym.cli_answers import answers_place, kept_answers
from deepgym.factory.approval import content_hashes
from deepgym.file_writing import write_atomically
from deepgym.models import is_control
from deepgym.qa.control_files import read_controls
from deepgym.qa.marks import (
    Marks,
    change,
    differing,
    known_answers,
    marks,
    renewed,
    told,
)
from deepgym.qa.report import QAReport
from deepgym.registry import IGNORED_NAMES, environment_dir

_BEFORE = '.marks'
"""Beside the folders of kept answers: the :class:`~deepgym.qa.marks.Marks` that a changed
environment is held against (see :func:`~deepgym.qa.marks.renewed`)."""


def files_of(target: str | Path) -> dict[str, str]:
    """A digest of each file of *target* that its grades can hang on, for :func:`since` after a run.
    Nothing if one of them cannot be read, or *target* has no folder."""
    folder = target if isinstance(target, Path) else environment_dir(target)
    try:
        return _grading_files(folder) if folder else {}
    except OSError:
        return {}


def since(target: str | Path, held: Mapping[str, str], report: QAReport) -> list[str]:
    """What has changed at *target* by the answers that are kept for it, for whoever repairs its
    verifier, and note what *report* gave them. Nothing if no file has, or none is kept. *held* are
    its files as the run began."""
    try:
        folder = target if isinstance(target, Path) else environment_dir(target)
        if folder is None or report.outage:
            return []
        answers, controls = kept_answers(target)[1], read_controls(folder)[0]
    except ValueError:  # The report says so, as for a name whose folder is gone.
        return []
    if not answers:
        return []
    try:
        files = _grading_files(folder)
    except OSError as exc:
        return [f'What a change does to the answers stays unknown: {exc.filename} is not readable']
    if files != held:  # Nobody knows which of the two verifiers graded which answer.
        what = some(differing(held, files))
        return [f'Changed while QA ran: {what}. Run it again to see what that did']
    known = known_answers(answers, controls)
    now, place = marks(report, files, known), answers_place(target) / _BEFORE
    try:
        before = Marks.model_validate_json(place.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        before = now
    write_atomically(place, renewed(before, now, passed=report.passed).model_dump_json())
    left_open = [control.answer for control in controls if control.kind == 'open']
    did = change(before, now, known, left_open)
    return told(did) if did.files else []


def _grading_files(folder: Path) -> dict[str, str]:
    """A digest of each file in *folder*, but for its controls and for what Python and a Mac's
    Finder leave behind."""
    return {
        name: digest
        for name, digest in content_hashes(folder).items()
        if not is_control(name)
        and not digest.startswith('directory ')
        and IGNORED_NAMES.isdisjoint(PurePosixPath(name).parts)
    }
