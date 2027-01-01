"""The end of a build whose gym is a session: before its person reads the grader, they can try
answers of their own there too, and so can a model."""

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


@pytest.mark.parametrize('mode', ['docker', 'local'])
def test_an_answer_of_the_persons_own_goes_among_the_controls(mode: str, gym: Path) -> None:
    lines = ending(_gated(mode, gym_path=str(gym))).splitlines()

    qa = f'deepgym qa {gym} --mutants --mode {mode}'
    own = (
        f'answers of your own, each as a JSON list of actions like {gym}/reference_actions.json, '
        f'wrong ones in {gym}/controls/must_fail/ and right ones in {gym}/controls/must_pass/'
    )
    (tries,) = (line for line in lines if 'try it three times' in line)
    if mode == 'local':  # The grader would run as this person, who reads it before that.
        assert lines[1:4] == [
            f'Next, before you open the grader: write {own}.',
            f'Then read {gym}/verifier.py, since --mode local runs the grader on your own machine '
            'as you.',
            f'Then score your answers: {qa}',
        ]
        assert lines[4:6] == [tries, f'Then approve the gym: {qa} --approve --by "YOUR NAME"']
    else:
        assert lines[1] == f'Next, before you open the grader: try it with {own}: {qa}'
        assert lines[2] == tries
        assert lines[3].startswith(f'Then read {gym}/verifier.py, and approve the gym: {qa} ')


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

    lines = ending(_gated(mode, gym_path=str(gym))).splitlines()

    (tries,) = (line for line in lines if 'try it three times' in line)
    said, _, command = tries.rpartition(': ')
    assert said.startswith('Then let ') and said.endswith(' to see if it is too easy')
    parser = argparse.ArgumentParser()
    cli_screen.add_arguments(parser)
    asked = parser.parse_args(shlex.split(command)[2:])
    assert (asked.tasks, asked.agent) == ([str(gym)], agent)
    assert (asked.mode, asked.allow_local_exec) == (runs_in, False)
    check_fit(asked, {'ledger': load_environment_dir(gym)}, {asked.model: agent})


def test_one_without_a_tool_for_a_model_is_not_given_to_one(gym: Path) -> None:
    metadata = gym / 'metadata.json'
    settings = json.loads(metadata.read_text()) | {'allowed_actions': ['done']}
    metadata.write_text(json.dumps(settings))

    _, own, read, _ = ending(_gated('e2b', gym_path=str(gym))).splitlines()

    assert own.endswith(f': deepgym qa {gym} --mutants --mode e2b')
    assert read.startswith(f'Then read {gym}/verifier.py, and approve the gym: ')
