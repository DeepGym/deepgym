"""The page of a build that ended too early names the command that goes on with it."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from shutil import rmtree
from unittest.mock import Mock

import pytest

from deepgym.factory.build_record import BuildRecord
from deepgym.factory.build_store import BuildLog, agent_home, builds_dir
from deepgym.factory.builder_gate import GateNotRunError
from deepgym.qa.report import QAReport, QAStatus
from deepgym.redaction import redactor
from tests import resume_stand_in, test_builder
from tests.build_records import AGENT_CRASH, a_build, a_record, a_report
from tests.console_client import make_client
from tests.resume_stand_in import STEP, Claude, Ending, crashed, gives_up, refused, stopped

source = test_builder.source  # The same fixtures, bound here so pytest finds them by name.
claude, gate = resume_stand_in.claude, resume_stand_in.gate
pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.


def _named(tmp_path: Path, build: BuildRecord, **console: Path) -> str | None:
    """The command that the page of *build* shows."""
    client = make_client(tmp_path, **console)
    return client.get(f'/api/builds/{build.id}').json()['go_on_command']


def _ended(
    workspace: Path, outcome: QAReport | Exception = AGENT_CRASH, **fields: object
) -> BuildRecord:
    """A build that ended with *outcome* in *workspace* after a first step. One that crashed there
    can go on, if its *fields* do not say otherwise."""
    workspace.mkdir()
    build = a_build(outcome, STEP, workspace=str(workspace), **fields)
    agent_home(builds_dir(), build.id).mkdir(parents=True)
    return build


@pytest.mark.parametrize('ends', [stopped, refused, crashed, gives_up])
def test_without_a_gym_its_agent_goes_on(
    ends: Callable[[Path], Ending],
    claude: Claude,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    claude.works[0] = ends
    claude.built()

    command = _named(tmp_path, claude.record())

    assert command == f'DEEPGYM_BUILDS_DIR={claude.builds} deepgym build --resume {claude.out}'
    assert f' {command}\n' in capsys.readouterr().err  # The terminal has named the same one.
    assert claude.resumed() == 0
    assert _named(tmp_path, claude.record()) is None


@pytest.mark.parametrize('ends', [KeyboardInterrupt(), GateNotRunError('No Docker')], ids=repr)
def test_a_gym_that_was_not_checked_is_checked(
    ends: BaseException,
    claude: Claude,
    gate: Mock,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    claude.works, gate.side_effect = [claude.leaves_a_gym], ends
    claude.built('--mode', 'local', '--unsafe-local-qa')
    build = claude.record()

    command = _named(tmp_path, build)

    assert command == f'deepgym qa {build.gym_path} --mutants --mode local'
    assert f' {command}\n' in capsys.readouterr().err
    rmtree(claude.out)  # The gym is a copy beside it, so a later build may work there.
    _ended(claude.out)
    assert _named(tmp_path, build) == command
    rmtree(build.gym_path)
    assert _named(tmp_path, build) is None


def test_a_build_goes_on_only_once_it_has_ended(tmp_path: Path) -> None:
    (workspace := tmp_path / 'out').mkdir()
    log = BuildLog.start(a_record(workspace=str(workspace)), redactor(()))
    log.agent_home()
    log.event(STEP)
    running = _named(tmp_path, log.record)

    os.close(log._lock)  # As the kernel does once its process was killed.

    assert running is None
    assert (_named(tmp_path, log.record) or '').endswith(f' deepgym build --resume {workspace}')


@pytest.mark.parametrize(
    'fields', [{'headless': False}, {'agent': 'codex'}, {'repair': True}, {'source_redacted': True}]
)
def test_a_build_that_can_only_start_again_names_nothing(
    tmp_path: Path, fields: dict[str, object]
) -> None:
    assert _named(tmp_path, _ended(tmp_path / 'one')) is not None
    assert _named(tmp_path, _ended(tmp_path / 'another', **fields)) is None


@pytest.mark.parametrize('verdict', ['pass', 'fail', 'inconclusive'])
def test_a_gym_that_was_checked_names_nothing(tmp_path: Path, verdict: QAStatus) -> None:
    (gym := tmp_path / 'gym').mkdir()

    build = _ended(tmp_path / 'out', a_report(verdict), gym='ledger', gym_path=str(gym))

    assert _named(tmp_path, build) is None


def test_a_gym_that_could_not_be_checked_names_nothing(tmp_path: Path) -> None:
    """The agent has left one, and it has to be corrected."""
    link = ValueError('Agent-authored gym contains a link')

    assert _named(tmp_path, _ended(tmp_path / 'out', link, gym='ledger')) is None


def test_a_workspace_that_is_gone_or_has_a_later_build_is_not_named(tmp_path: Path) -> None:
    build = _ended(workspace := tmp_path / 'out')
    workspace.rmdir()
    gone = _named(tmp_path, build)

    later = _ended(workspace)

    assert (gone, _named(tmp_path, build)) == (None, None)
    assert _named(tmp_path, later) is not None


@pytest.mark.parametrize(
    ('folder', 'before'),
    [('.deepgym/builds', ''), ('all builds', "DEEPGYM_BUILDS_DIR='{}/all builds' ")],
)
@pytest.mark.parametrize('set_to', [None, 'another'])
def test_the_command_looks_where_the_server_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: str, before: str, set_to: str | None
) -> None:
    """Whoever starts the server can give it a folder of its own."""
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('DEEPGYM_BUILDS_DIR', str(tmp_path / folder))
    build = _ended(workspace := tmp_path / 'out')
    monkeypatch.delenv('DEEPGYM_BUILDS_DIR')
    if set_to:
        monkeypatch.setenv('DEEPGYM_BUILDS_DIR', str(tmp_path / set_to))
        before = before or 'DEEPGYM_BUILDS_DIR={}/.deepgym/builds '

    command = _named(tmp_path, build, builds_dir=tmp_path / folder)

    assert command == f'{before.format(tmp_path)}deepgym build --resume {workspace}'
