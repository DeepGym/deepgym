"""The real Claude Code, locked as a second AI is, cannot get at the verifier: the check that runs
before each session, with a model of our own on 127.0.0.1. Skipped without the CLI. Run with Claude
Code 2.1.358 on macOS."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from subprocess import CompletedProcess
from typing import Any

import pytest

from deepgym.factory import second_ai, second_ai_probe
from deepgym.factory.build_store import session_events
from deepgym.factory.builder_path import cli_program
from deepgym.factory.builder_start import NotReadyError
from deepgym.factory.second_ai import BlindSession
from deepgym.factory.second_ai_probe import MADE_UP, check_blind
from deepgym.factory.stand_in_model import run_claude
from tests import test_builder
from tests.test_answer_inputs import gym
from tests.test_builder_reads_cli import _cli

__all__ = ['gym']  # A fixture, bound here so that pytest finds it.
pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.
_PLATFORM = sys.platform  # bare_host shows it Linux; the lock needs this system's rules.


@pytest.fixture
def session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> BlindSession:
    monkeypatch.setattr('sys.platform', _PLATFORM)
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    (tmp_path / 'reports').mkdir()
    workspace, home = tmp_path / 'session/work', tmp_path / 'session/home'
    workspace.mkdir(parents=True)
    home.mkdir()
    (workspace / 'task.md').write_text('Halve it.')
    return BlindSession(cli_program('claude', _cli('claude')), MADE_UP, workspace, home)


def test_it_cannot_get_at_the_verifier(session: BlindSession, gym: Path) -> None:
    check_blind(session, gym)


def test_its_sandbox_refuses_the_commands(
    session: BlindSession, gym: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If a rule did, nothing would be known of the sandbox."""
    said: list[str] = []

    def run(*args: Any, **more: Any) -> CompletedProcess[str]:
        done = run_claude(*args, **more)
        said.append(done.stdout)
        return done

    monkeypatch.setattr(second_ai_probe, 'run_claude', run)
    check_blind(session, gym)

    end = next(event for event in session_events(said[0]) if event.get('type') == 'result')
    assert {denied['tool_name'] for denied in end['permission_denials']} == {'Read', 'Glob', 'Grep'}


def test_a_name_that_a_shell_would_cut_hides_nothing(session: BlindSession, gym: Path) -> None:
    """A command that the shell does not understand would look like one that was refused."""
    beside = Path(shutil.copytree(gym, session.workspace / "Ada's gym (2)"))

    with pytest.raises(NotReadyError, match='get at the verifier with a command, '):
        check_blind(session, beside)


def test_one_that_cannot_even_read_its_task_is_no_proof(session: BlindSession, gym: Path) -> None:
    (session.workspace / 'task.md').unlink()

    with pytest.raises(NotReadyError, match='did not run a command in its folder'):
        check_blind(session, gym)


def test_it_is_not_started_where_it_could(session: BlindSession, gym: Path) -> None:
    beside = Path(shutil.copytree(gym, session.workspace / 'gym'))

    with pytest.raises(NotReadyError) as refused:
        check_blind(session, beside)

    said = str(refused.value)
    assert (
        'It could get at the verifier with a command, the verifier with a file tool, the list of '
        'its files, that list with a file tool, a search in its files. Move' in said
    )


def test_it_is_not_started_where_it_could_read_deepgym_itself(
    session: BlindSession, gym: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check has to look where the package is: nothing can be read where it is not."""
    monkeypatch.setattr(second_ai, 'deepgym_packages', lambda: [])

    with pytest.raises(NotReadyError, match='get at the deepgym package. Install DeepGym into a'):
        check_blind(session, gym)
