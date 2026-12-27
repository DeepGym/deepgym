"""Shared setup for the build tests: records as ``deepgym build`` writes them, with no build run."""

import os
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from pydantic import JsonValue

from deepgym.factory.build_record import BuildRecord
from deepgym.factory.build_store import BuildLog, new_build_id
from deepgym.qa.report import QACheck, QAReport, QAStatus
from deepgym.redaction import redactor

HALF_EMOJI = '\ud83d'
"""What an agent CLI prints when it cuts its output inside an emoji."""

AGENT_CRASH = ValueError('claude exited with code 17. QA did not run.')
"""What ends a build whose agent CLI failed."""

WAIT_SECONDS = 60.0
"""How long a test waits for a build in another process before it fails instead of hanging."""


def until(seen: Callable[[], object]) -> None:
    """Wait for *seen* to return something true; fail after ``WAIT_SECONDS``."""
    deadline = time.monotonic() + WAIT_SECONDS
    while not seen():
        assert time.monotonic() < deadline, 'the build in the other process did not get there'
        time.sleep(0.02)


def a_record(**fields: object) -> BuildRecord:
    """A headless Claude build that has just started; *fields* replace its values."""
    values = {
        'id': new_build_id(),
        'source': '/src/repo',
        'source_redacted': False,
        'agent': 'claude',
        'headless': True,
        'mode': 'docker',
        'unsafe_local_qa': False,
        'guide': 'CLAUDE.md',
        'workspace': '/work/deepgym-build-1',
        'started_at': datetime.now(timezone.utc),
    }
    return BuildRecord.model_validate(values | fields)


def a_report(status: QAStatus, *more: str, score: float | None = None) -> QAReport:
    """A gate report whose checks, the reference's and any named in *more*, all say *status*,
    each with *score*."""
    names = ('reference_passes', *more)
    checks = [
        QACheck(name=name, status=status, details=f'{name} said so', score=score) for name in names
    ]
    return QAReport(environment='ledger', checks=checks)


def a_build(outcome: QAReport | BaseException, *events: JsonValue, **fields: object) -> BuildRecord:
    """Store a build that printed *events* and ended with *outcome*; return its record."""
    log = BuildLog.start(a_record(**fields), redactor(()))
    for event in events:
        log.event(event)
    if isinstance(outcome, QAReport):
        log.gated(outcome, fields.get('environment_sha256'))
    log.__exit__(None, None if isinstance(outcome, QAReport) else outcome, None)
    return log.record


def a_workspace(tmp_path: Path) -> Path:
    """Make a workspace as a build leaves it, with links that point out of it; return it."""
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'secret.txt').write_text('kept out of every build')
    workspace = tmp_path / 'deepgym-build-1'
    gym = workspace / 'envs' / 'ledger'
    gym.mkdir(parents=True)
    for folder in ('.deepgym-preview', '.tmp', 'qa'):
        (workspace / folder).mkdir()
    (workspace / 'CLAUDE.md').write_text('The guide')
    (workspace / 'SOURCE.md').write_text('Where the task came from\n')
    (workspace / '.deepgym-preview' / 'live').write_text('')
    (workspace / '.tmp' / 'scratch').write_text('x')
    (workspace / 'qa' / 'ledger.json').write_text('{}')
    (gym / 'task.md').write_text('Sum the ledger in €', encoding='utf-8')
    (gym / 'CLAUDE.md').write_text('A file of the gym, not the guide')
    (gym / 'data.bin').write_bytes(b'\xff\x00\x01')
    (gym / 'link.txt').symlink_to(outside / 'secret.txt')
    os.link(outside / 'secret.txt', gym / 'hard-link.txt')
    (workspace / 'linked').symlink_to(outside, target_is_directory=True)
    os.mkfifo(workspace / 'pipe')
    return workspace
