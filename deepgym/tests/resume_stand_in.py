"""A stand-in for the Claude Code of a headless build that ends without a gym and goes on later."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import Mock

import pytest

from deepgym.factory.build_record import BuildRecord
from deepgym.factory.build_store import BuildLog, load_builds
from deepgym.redaction import redactor
from tests.build_records import a_report
from tests.test_builder import _install
from tests.test_builder_renewal import _SESSION, _WELL, REFUSAL, failure, says
from tests.test_factory import _cli

RESULT = {'type': 'tool_result', 'tool_use_id': 'toolu_1', 'content': 'What the file says.'}
STEP = {'type': 'user', 'message': {'content': [RESULT]}, **_SESSION}

Ending = tuple[int, list[dict]]
"""The code that a run of the CLI ends with, and what it prints last."""


def stopped(workspace: Path) -> Ending:
    """With Ctrl-C."""
    raise KeyboardInterrupt


def refused(workspace: Path) -> Ending:
    return 1, REFUSAL


def at_a_limit(workspace: Path) -> Ending:
    return 1, failure('rate_limit', 429)


def crashed(workspace: Path) -> Ending:
    return 17, []


def gives_up(workspace: Path) -> Ending:
    return 0, [_WELL]


class Claude:
    """Stands in for each run of the CLI. It says which run it is, gets the result of a step if
    *begins*, and ends as the next of *works* does."""

    def __init__(self, source: Path, home: Path) -> None:
        self.source, self.out, self.builds = source, home / 'out', home / 'builds'
        self.works: list[Callable[[Path], Ending]] = []
        self.begins = True
        self.starts: list[list[str]] = []

    def __call__(
        self, argv: list[str], workspace: Path, env: dict[str, str], **options: object
    ) -> CompletedProcess[str]:
        self.starts.append(argv)
        begun = {'type': 'system', 'subtype': 'init', 'model': 'a-model', **_SESSION}
        printed = [begun, says(f'Run {len(self.starts)}.'), *([STEP] if self.begins else [])]
        for event in printed:
            options['on_line'](f'{json.dumps(event)}\n')
        code, last = self.works.pop(0)(workspace)
        for event in last:
            options['on_line'](f'{json.dumps(event)}\n')
        output = ''.join(f'{json.dumps(event)}\n' for event in [*printed, *last])
        return CompletedProcess(argv, code, output)

    def leaves_a_gym(self, workspace: Path) -> Ending:
        gym = workspace / 'envs/pass_at_k'
        shutil.copytree(self.source, gym, ignore=shutil.ignore_patterns('.git'))
        return 0, [_WELL]

    def built(self, *more: str) -> int:
        """Start the build, with *more* options, and return its exit code."""
        asked = ['--agent', 'claude', '--headless', '--out', str(self.out), *more]
        return _cli('build', str(self.source), *asked)

    def resumed(self, *more: str) -> int:
        return _cli('build', '--resume', str(self.out), *more)

    def record(self) -> BuildRecord:
        """The record of the one build there is."""
        (record,) = load_builds(self.builds)
        return record

    def killed(self) -> BuildRecord:
        """Leave the record of the build as one that was killed leaves it, and return that."""
        log = BuildLog.start(self.record().goes_on(), redactor(()), again=True)
        os.close(log._lock)
        return log.record


@pytest.fixture
def gate(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """The gate, which passes any gym."""
    gate = Mock(return_value=a_report('pass'))
    monkeypatch.setattr('deepgym.factory.builder.gate_build', gate)
    return gate


@pytest.fixture
def claude(source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gate: Mock) -> Claude:
    """The CLI on a machine with an API key. It leaves a gym if a test does not say otherwise."""
    _install('claude', source, '', tmp_path, monkeypatch)
    claude = Claude(source, tmp_path)
    claude.works = [stopped, claude.leaves_a_gym]
    monkeypatch.setattr('deepgym.factory.builder_steps.run_cli', claude)
    return claude
