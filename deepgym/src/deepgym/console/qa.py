"""QA routes: the per-environment reports ``deepgym qa`` writes, and the rules version of
this build (see deepgym.qa.report)."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter
from pydantic import ValidationError

from deepgym.console.deps import BuildsDirDep, QADirDep, RunStoreDep, TraceIndexDep
from deepgym.console.schemas import QARules
from deepgym.console.yours import built, listed_reports, one_list, ran
from deepgym.qa.report import QA_RULES_VERSION, QAReport

logger = logging.getLogger(__name__)

router = APIRouter(prefix='/qa', tags=['qa'])


def load_reports(qa_dir: Path) -> list[QAReport]:
    """Read every report in *qa_dir*, newest first; unreadable files are logged and skipped."""
    reports: list[QAReport] = []
    for path in sorted(qa_dir.glob('*.json')):
        try:
            report = QAReport.model_validate_json(path.read_text(encoding='utf-8'))
        except (OSError, ValidationError) as exc:
            logger.warning('Skipping QA report %s: %s', path, exc)
            continue
        reports.append(report.redacted())  # a saved report is cleaned as a new one is
    # timestamp() also orders hand-written reports whose time has no zone.
    return sorted(reports, key=lambda report: report.created_at.timestamp(), reverse=True)


@router.get('', response_model=list[QAReport])
def list_reports(
    qa_dir: QADirDep,
    traces: TraceIndexDep,
    runs: RunStoreDep,
    builds: BuildsDirDep,
    environment: str | None = None,
) -> list[QAReport]:
    """List the QA reports of your gyms (:func:`~deepgym.console.yours.listed_reports`),
    newest first, optionally for one *environment*: if none of its reports is listed, as for a
    library gym you checked but never ran, then all of them."""
    with one_list:
        reports = [r for r in load_reports(qa_dir) if environment in (None, r.environment)]
        listed = listed_reports(reports, ran(traces, runs), built(builds))
        return listed or (reports if environment else [])


@router.get('/rules', response_model=QARules)
def current_rules() -> QARules:
    """Tell the UI the QA rules version of this build, to mark a report written under another."""
    return QARules(rules_version=QA_RULES_VERSION)
