"""The end of a build whose gym is a session: a model can try that too, before its person reads the
grader."""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path

import pytest

from deepgym import cli_screen
from deepgym.factory.build_ending import ending
from deepgym.registry import load_environment_dir
from deepgym.screen_ready import check_fit
from tests.test_build_ending import _gated
from tests.test_qa_artifact_checks import _SOUND, _TOTALS, _ledger, _write


@pytest.fixture
def gym(tmp_path: Path) -> Path:
    return _ledger(tmp_path, _SOUND, _write(_TOTALS))


@pytest.mark.parametrize(
    ('claude', 'agent'), [('/bin/claude', 'claude-code'), (None, 'openai-tool')]
)
@pytest.mark.parametrize(('mode', 'runs_in'), [('e2b', 'e2b'), ('local', 'docker')])
def test_a_model_can_try_it_but_never_on_this_machine(
    mode: str,
    runs_in: str,
    claude: str | None,
    agent: str,
    gym: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr('deepgym.factory.build_ending.shutil.which', lambda _: claude)

    _, tries, read, _ = ending(_gated(mode, gym_path=str(gym))).splitlines()

    said, _, command = tries.rpartition(': ')
    assert said.startswith('Next: let ') and said.endswith(' to see if it is too easy')
    parser = argparse.ArgumentParser()
    cli_screen.add_arguments(parser)
    asked = parser.parse_args(shlex.split(command)[2:])
    assert (asked.tasks, asked.agent) == ([str(gym)], agent)
    assert (asked.mode, asked.allow_local_exec) == (runs_in, False)
    check_fit(asked, {'ledger': load_environment_dir(gym)}, {asked.model: agent})
    assert read.startswith(f'Then read {gym}/verifier.py, and approve the gym: ')


def test_one_without_a_tool_for_a_model_is_only_read(gym: Path) -> None:
    metadata = gym / 'metadata.json'
    settings = json.loads(metadata.read_text()) | {'allowed_actions': ['done']}
    metadata.write_text(json.dumps(settings))

    _, read, _ = ending(_gated('e2b', gym_path=str(gym))).splitlines()

    assert read.startswith(f'Next: read {gym}/verifier.py, and approve the gym: ')
