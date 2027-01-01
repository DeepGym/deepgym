"""``deepgym new`` in a build leaves out what belongs to the example alone: a headless Claude Code
can overwrite such a file but not delete it, so it stayed in the finished gym."""

import json
import shutil
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym.factory.builder_preview import preview_channel
from deepgym.factory.scaffold import KINDS, scaffold
from tests.test_builder_gate_check import _gate
from tests.test_factory import _FILES, _cli, _files

_EXAMPLES_OWN = {
    'function': {'controls/must_fail/float_math.py', 'controls/must_pass/decimal_parse.py'},
    'script': set(),
    'repo-patch': {'repo/amounts.py', 'controls/must_zero/input_length.diff'},
    'multi-turn': {'amounts.py', 'controls/must_zero/input_length.json'},
}


@pytest.mark.parametrize('kind', KINDS)
def test_a_build_gets_the_scaffold_without_the_examples_own_files(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    whole = tmp_path / 'by_hand' / 'cents'
    assert _cli('new', 'cents', '--kind', kind, '--dir', str(whole.parent)) == 0
    assert _files(whole) == _FILES[kind]
    assert 'It is a working example.' in capsys.readouterr().out

    monkeypatch.setenv('DEEPGYM_BUILD_CHANNEL', str(tmp_path / '.deepgym-preview'))
    gym = tmp_path / 'envs' / 'cents'
    assert _cli('new', 'cents', '--kind', kind, '--dir', str(gym.parent)) == 0

    assert _files(gym) == _FILES[kind] - _EXAMPLES_OWN[kind]
    assert all((gym / rel).read_bytes() == (whole / rel).read_bytes() for rel in _files(gym))
    created, *listed = capsys.readouterr().out.partition('\n\n')[0].splitlines()
    assert created == f'Created {gym} from the to_cents example (--kind {kind}):'
    assert {line.strip() for line in listed} == _files(gym)


def test_a_build_is_told_what_is_left_out_and_the_two_commands_it_may_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """The gym is no working example then, and a build refuses ``deepgym check``."""
    monkeypatch.setenv('DEEPGYM_BUILD_CHANNEL', str(tmp_path / '.deepgym-preview'))
    assert _cli('new', 'cents', '--kind', 'repo-patch', '--dir', str(tmp_path)) == 0
    said = capsys.readouterr().out.partition('\n\n')[2]
    assert said == (
        "The example's own code and controls are left out. Rewrite each file for your task, and "
        'add the code and the controls/ that it needs.\n'
        'In a build (DEEPGYM_BUILD_CHANNEL is set), use deepgym qa envs/NAME --mode MODE. It runs '
        'every check. To try one answer, use deepgym run envs/NAME --solution FILE.\n'
    )


@pytest.mark.parametrize('left', ['a build that ended', 'a workspace that is gone', 'another'])
@pytest.mark.parametrize(
    'command', [['check'], ['qa'], ['qa', '--approve'], ['run', '--solution', 'x']]
)
def test_a_variable_left_in_a_shell_is_named_by_what_it_changes(
    command: list[str],
    left: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    gym = scaffold('cents', 'function', tmp_path / 'envs')
    workspace = tmp_path if left == 'a build that ended' else tmp_path / 'other'
    (workspace / 'envs').mkdir(parents=True, exist_ok=True)
    with preview_channel(workspace, 'docker') as channel:
        monkeypatch.setenv('DEEPGYM_BUILD_CHANNEL', channel)
    if left == 'a workspace that is gone':
        shutil.move(gym, workspace / 'envs')
        gym = workspace / 'envs' / 'cents'
        shutil.rmtree(channel)

    assert _cli(command[0], str(gym), '--mode', 'docker', *command[1:]) == 2

    told = capsys.readouterr().err
    assert 'DEEPGYM_BUILD_CHANNEL' in told
    if command in (['qa'], ['run', '--solution', 'x']):  # The others name these two.
        assert 'unset' in told


def test_qa_on_the_untouched_scaffold_ends_with_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gym = scaffold('cents', 'repo-patch', tmp_path / 'envs', example=False)
    assert 'repo' in json.loads((gym / 'metadata.json').read_text())['support_files']
    client = Mock()
    monkeypatch.setattr('deepgym.factory.builder_gate.qa_client', client)

    refused = [check.details for check in _gate(gym).checks if check.status == 'fail']

    client.assert_not_called()  # Nothing ran.
    assert refused == [
        "support file 'repo' for cents is missing: add it, or take it out of support_files in "
        'metadata.json'
    ]
