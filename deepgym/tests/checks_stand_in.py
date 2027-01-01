"""A build whose agent does in its workspace what a test says, and whose checks run nothing: the
gate is the real one, but for what it runs."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.factory.builder_gate import GateNotRunError, gate_build
from deepgym.factory.builder_preview import PREVIEW_DIR, request_preview
from deepgym.qa import QACheck, QAReport
from deepgym.qa.report import MUTANTS_CHECK
from tests import resume_stand_in
from tests.resume_stand_in import Claude, Ending

claude_fixture, gate = resume_stand_in.claude, resume_stand_in.gate

GYM = 'envs/pass_at_k'
DOWN = GateNotRunError('Docker does not answer.')
_CHECKS = ('reference_passes', 'deterministic', 'empty_fails', 'hack_resistant', 'controls')

Step = Callable[[Path], object]
"""What the agent does in its workspace."""


class QA:
    """Stands in for what a gate runs. It passes, or ends as the next of *ends* says: with these
    checks otherwise, or with an error."""

    def __init__(self) -> None:
        self.ran: list[str] = []
        self.ends: list[dict[str, str] | Exception] = []
        self.meanwhile: Callable[[], object] = lambda: None
        self.broken = QACheck(name=MUTANTS_CHECK, status='pass', details='')
        """What it says of the broken versions of a reference."""

    def __call__(self, gym: Path, *_: object) -> QAReport:
        self.ran.append(gym.name)
        self.meanwhile()
        end = self.ends.pop(0) if self.ends else {}
        if isinstance(end, Exception):
            raise end
        found = dict.fromkeys(_CHECKS, 'pass') | end
        said = 'What it says.'
        checks = [QACheck(name=name, status=end, details=said) for name, end in found.items()]
        return QAReport.from_run(gym.name, checks)


@pytest.fixture
def qa(monkeypatch: pytest.MonkeyPatch) -> QA:
    qa, gate = QA(), 'deepgym.factory.builder_gate'
    monkeypatch.setattr(f'{gate}.qa_client', lambda mode: DeepGym(mode='local'))
    monkeypatch.setattr(f'{gate}.run_qa', qa)
    monkeypatch.setattr(f'{gate}.reference_mutation_check', lambda *_: qa.broken)
    return qa


@pytest.fixture
def claude(claude_fixture: Claude, monkeypatch: pytest.MonkeyPatch) -> Claude:
    monkeypatch.setattr('deepgym.factory.builder.gate_build', gate_build)
    return claude_fixture


def asks(workspace: Path, mode: str = 'docker') -> QAReport:
    """Ask for a check, as ``deepgym qa`` does in a build."""
    return request_preview(workspace / PREVIEW_DIR, workspace / GYM, mode)[0]


def asks_in_vain(workspace: Path) -> None:
    with pytest.raises(ValueError):
        asks(workspace)


def writes(name: str, text: str = '\n') -> Step:
    """Add *text* to the file *name*, or make it."""

    def step(workspace: Path) -> None:
        path = workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a') as file:
            file.write(text)

    return step


def takes(claude: Claude, *steps: Step) -> Callable[[Path], Ending]:
    """Leave a gym and a note on its source, and take these *steps*."""

    def works(workspace: Path) -> Ending:
        ending = claude.leaves_a_gym(workspace)
        (workspace / 'SOURCE.md').write_text('A fix and its parent revision.\n')
        for step in steps:
            step(workspace)
        return ending

    return works
