"""A build that is stopped says how to go on later: with its agent until that has left a gym, and
with the check alone from then on."""

import argparse
import shlex
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym import cli_build
from deepgym.cli import _build_parser
from deepgym.factory.build_ending import after_a_stop
from deepgym.factory.builder_gate import GateNotRunError
from deepgym.qa import QAReport, run_qa
from tests import repair_stand_in, resume_stand_in, test_builder
from tests.build_records import a_record
from tests.repair_stand_in import Agent, repaired, verifier
from tests.resume_stand_in import Claude
from tests.test_factory import _cli

source = test_builder.source  # The same fixtures, bound here so pytest finds them by name.
claude, gate = resume_stand_in.claude, resume_stand_in.gate
gym_fixture, gym = repair_stand_in.gym_fixture, repair_stand_in.gym
agent, hole = repair_stand_in.agent, repair_stand_in.hole
pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.

_AGENT, _CHECK = 'To go on with this build later: ', 'To check its gym later: '


def _named(said: str, after: str) -> str:
    """The one command that a stopped build names, and only *after* these words."""
    (line,) = [line for line in said.splitlines() if line.startswith('To ')]
    assert line.startswith(after)
    return line.removeprefix(after)


def test_a_stop_in_the_check_names_the_check_and_that_works_as_printed(
    claude: Claude,
    gate: Mock,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    usual = claude.builds
    claude.out, claude.builds = usual.parent / 'my gyms/first try', usual.with_name('all builds')
    claude.out.parent.mkdir()
    claude.works, gate.side_effect = [claude.leaves_a_gym], KeyboardInterrupt
    monkeypatch.setenv('DEEPGYM_BUILDS_DIR', str(claude.builds))

    assert claude.built('--mode', 'local', '--unsafe-local-qa') == 130

    check = _named(capsys.readouterr().err, _CHECK)
    assert claude.resumed() == 2
    assert f' cannot go on: it has left a gym.\nNext: {check}\n' in capsys.readouterr().err

    monkeypatch.setenv('DEEPGYM_BUILDS_DIR', str(usual))  # It was given for the build alone.
    assert _cli(*shlex.split(check)[1:]) == 0
    assert 'Environments: 1 passed, 0 failed, ' in capsys.readouterr().out
    assert len(claude.starts) == 1


def test_a_stop_before_the_gym_is_taken_names_the_way_back_to_the_agent(
    claude: Claude,
    gate: Mock,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    claude.works = [claude.leaves_a_gym, resume_stand_in.gives_up]
    with monkeypatch.context() as stop:
        stop.setattr('deepgym.factory.builder.only_gym', Mock(side_effect=KeyboardInterrupt))
        assert claude.built() == 130

    named = _named(capsys.readouterr().err, _AGENT)
    assert named.endswith(f' deepgym build --resume {claude.out}')

    gate.side_effect = KeyboardInterrupt  # Stopped once more, now in the check.
    assert claude.resumed() == 130
    assert _named(capsys.readouterr().err, _CHECK).startswith('deepgym qa ')


def test_a_check_that_fails_to_run_was_not_stopped(
    claude: Claude, gate: Mock, capsys: pytest.CaptureFixture[str]
) -> None:
    claude.works, gate.side_effect = [claude.leaves_a_gym], GateNotRunError('Docker is down')

    assert claude.built() == 2

    said = capsys.readouterr().err
    assert 'Next, once that works: deepgym qa ' in said
    assert _CHECK not in said


def test_a_repair_that_is_stopped_in_its_check_names_the_copy(
    gym: Path,
    hole: str,
    agent: Agent,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def stops(target: Path, *asked: object) -> QAReport:
        if target.parent.name == 'envs':  # The agent's copy.
            raise KeyboardInterrupt
        return run_qa(target, *asked)

    agent.writes({'verifier.py': verifier()})
    monkeypatch.setattr('deepgym.factory.repair_gate.run_qa', stops)

    assert repaired(gym) == 130

    out, err = capsys.readouterr()
    (copy,) = [line.removeprefix('Gym: ') for line in out.splitlines() if line.startswith('Gym: ')]
    check = _named(err, 'To check the repaired copy later: ')
    assert shlex.split(check) == ['deepgym', 'qa', copy, '--mutants', '--mode', 'local']


def _modes() -> list[str]:
    """Those that a build takes."""
    parser = argparse.ArgumentParser()
    cli_build.add_arguments(parser)
    (mode,) = [action for action in parser._actions if action.dest == 'mode']
    return list(mode.choices)


@pytest.mark.parametrize('mode', _modes())
def test_the_check_runs_where_the_build_would_have_run_it(mode: str) -> None:
    said = after_a_stop(a_record(mode=mode, gym_path='/my gyms/envs/cents'))

    asked = _build_parser().parse_args(shlex.split(said.removeprefix(f'{_CHECK}deepgym ')))
    assert (asked.command, asked.envs) == ('qa', ['/my gyms/envs/cents'])
    assert (asked.mode, asked.mutants) == (mode, True)
