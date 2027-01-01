"""What a build says before its session if this machine has a Node and its commands can start none.
With the real CLIs: test_builder_programs_cli.py."""

import os
import subprocess
from pathlib import Path

import pytest

from deepgym.factory import node_check
from deepgym.factory.builder_path import SYSTEM
from deepgym.factory.builder_sandbox import AgentName
from deepgym.factory.node_check import check_node
from deepgym.factory.stand_in_model import Order
from tests import resume_stand_in, test_builder
from tests.resume_stand_in import Claude
from tests.test_builder_installs import _file

# The same fixtures, bound here so pytest finds them by name.
source, claude, gate = test_builder.source, resume_stand_in.claude, resume_stand_in.gate
pytestmark = pytest.mark.usefixtures('cli_host', 'builds')

Said = pytest.CaptureFixture[str]
_AGENTS = pytest.mark.parametrize('agent', ['claude', 'codex'])


@pytest.fixture
def builds(builds_dir: Path) -> Path:
    """The folder of all builds, which the check of the CLI has made by then."""
    builds_dir.mkdir()
    return builds_dir


def _cli(agent: AgentName, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runs: str) -> str:
    """A stand-in for the CLI of *agent*, which lets the shell line *runs* have each command."""

    def run_claude(
        argv: list[str], workspace: Path, env: dict[str, str], order: Order, *, check: bool
    ) -> None:
        subprocess.run([argv[0], '--', 'bash', '-c', order[1]['command']], cwd=workspace, env=env)

    monkeypatch.setattr(node_check, 'run_claude', run_claude)
    until = 'while [ "$1" != -- ]; do shift; done; shift'
    return str(_file(tmp_path / 'cli' / agent, f'#!/bin/bash\n{until}\n{runs}\n'))


def _node(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, starts: str) -> Path:
    """A stand-in for Node, first on PATH, that says where it is and then does as *starts*."""
    node = (tmp_path / 'host/bin/node').resolve()
    _file(node, f'#!/bin/bash\n[ "$2" = 1 ] || exec echo {node}\n{starts}\n')
    monkeypatch.setenv('PATH', os.pathsep.join([str(node.parent), *SYSTEM]))
    return node


@_AGENTS
def test_a_node_that_does_not_start_is_said_with_what_it_says(
    agent: AgentName,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: Said,
    builds: Path,
) -> None:
    """As conda's, whose libraries lie in a folder of the person's beside it."""
    node = _node(tmp_path, monkeypatch, 'echo "node: no libnode.so." >&2; exit 127')
    check_node(agent, _cli(agent, tmp_path, monkeypatch, 'exec "$@"'))
    assert capsys.readouterr().out == (
        f'The agent gets no Node: {node} does not start in a build. It says: node: no libnode.so. '
        'If your gym needs it, stop here and put the folder of another one first on your PATH, '
        'such as one from nodejs.org or nvm.\n'
    )
    assert list(builds.iterdir()) == []


@_AGENTS
def test_nothing_is_said_of_a_node_that_starts(
    agent: AgentName, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Said
) -> None:
    _node(tmp_path, monkeypatch, 'echo 1')
    check_node(agent, _cli(agent, tmp_path, monkeypatch, 'exec "$@"'))
    assert capsys.readouterr().out == ''


def test_nothing_is_said_if_claude_code_ran_no_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Said
) -> None:
    """The session says why itself."""
    _node(tmp_path, monkeypatch, 'exit 1')
    check_node('claude', _cli('claude', tmp_path, monkeypatch, 'exit 1'))
    assert capsys.readouterr().out == ''


@_AGENTS
def test_a_machine_without_node_starts_no_cli_and_hears_nothing(
    agent: AgentName,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: Said,
) -> None:
    monkeypatch.setenv('PATH', str(tmp_path))
    started = tmp_path / 'started'
    check_node(agent, _cli(agent, tmp_path, monkeypatch, f'touch {started}'))
    assert capsys.readouterr().out == '' and not started.exists()


def test_a_build_says_it_before_it_starts_and_when_it_goes_on(
    claude: Claude, monkeypatch: pytest.MonkeyPatch, capsys: Said
) -> None:
    for start in ('builder', 'builder_resume'):
        monkeypatch.setattr(f'deepgym.factory.{start}.check_node', lambda *cli: print(*cli))
    claude.built()
    built = capsys.readouterr().out
    claude.resumed()
    resumed = capsys.readouterr().out
    for said, starts in ((built, 'Claude Code writes the gym now'), (resumed, 'Claude Code goes')):
        assert 'claude ' in said.partition(starts)[0].splitlines()[-1]
