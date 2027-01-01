"""What an answer gets from the gym of a build, as ``deepgym run`` tells the agent there."""

from __future__ import annotations

import json
import re
import shlex
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym.exceptions import TimeoutError
from deepgym.factory.builder_preview import preview_channel, request_run
from deepgym.factory.builder_run import run_answer
from deepgym.factory.scaffold import Kind, scaffold
from deepgym.models import RunResult
from tests.test_builder_preview import gym
from tests.test_factory import _cli
from tests.test_qa_mutants import needs_sandbox

__all__ = ['gym']  # Bound here so pytest finds it.


@needs_sandbox
@pytest.mark.parametrize(
    ('kind', 'answer', 'ends'),
    [
        ('function', 'reference_solution.py', 0),
        ('function', 'controls/must_fail/float_math.py', 1),
        ('function', 'task.md', 1),  # No Python.
        ('repo-patch', 'reference_solution.diff', 0),
        ('repo-patch', 'controls/must_zero/input_length.diff', 1),
    ],
)
def test_it_shows_what_the_command_shows_outside_a_build(
    kind: Kind,
    answer: str,
    ends: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gym = scaffold('cents', kind, tmp_path / 'envs')
    with (gym / 'verifier.py').open('a') as verifier:
        verifier.write("\nimport sys\n\nprint('a word', file=sys.stderr)\n")

    def shown(mode: str) -> tuple[str, dict[str, object]]:
        run = ['run', str(gym), '--solution', str(gym / answer), '--mode', mode]
        assert _cli(*run) == ends
        table = re.sub(r'(?m)^Using the folder .*\n|Time: .*', '', capsys.readouterr().out)
        assert _cli(*run, '--json') == ends
        whole = json.loads(capsys.readouterr().out)
        return table, {name: whole[name] for name in ('score', 'passed', 'output', 'cases')}

    with preview_channel(tmp_path, 'local', unsafe_local_qa=True) as channel:
        monkeypatch.setenv('DEEPGYM_BUILD_CHANNEL', channel)
        in_a_build = shown('docker')  # It runs in the mode of the build, whatever it names.
    monkeypatch.delenv('DEEPGYM_BUILD_CHANNEL')

    assert in_a_build == shown('local')
    assert in_a_build[0].endswith('\n  Stderr:\n    a word\n')


@needs_sandbox
def test_a_verifier_that_breaks_says_how(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gym = scaffold('cents', 'function', tmp_path / 'envs')
    (gym / 'verifier.py').write_text('def (\n')
    with preview_channel(tmp_path, 'local', unsafe_local_qa=True) as channel:
        monkeypatch.setenv('DEEPGYM_BUILD_CHANNEL', channel)
        assert _cli('run', str(gym), '--solution', 'x = 1\n', '--json') == 2
    result = json.loads(capsys.readouterr().out)
    assert result['error_type'] == 'verifier_error' and 'SyntaxError' in result['output']


def test_a_verifier_that_hangs_says_so(
    tmp_path: Path, gym: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One that has not read the answer yet. After that the answer gets 0."""

    def hangs(*_: object) -> RunResult:
        time.sleep(0.05)
        raise TimeoutError('Verifier exceeded 6s')

    (gym / 'verifier.py').touch()
    monkeypatch.setattr('deepgym.factory.builder_run.qa_client', lambda _: Mock(run=hangs))
    with preview_channel(tmp_path, 'docker') as channel:
        result = request_run(Path(channel), gym, 'x = 1\n')
    assert (result.output, result.error_type) == ('Verifier exceeded 6s', 'timeout')
    assert result.execution_time_ms > 49


@pytest.mark.parametrize('how', [[], ['--json']])
def test_what_is_wrong_with_the_gym_names_the_agents_own_files(
    how: list[str],
    tmp_path: Path,
    gym: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with preview_channel(tmp_path, 'docker') as channel:
        monkeypatch.setenv('DEEPGYM_BUILD_CHANNEL', channel)
        assert _cli('run', str(gym), '--solution', 'x', *how) == 2
    out, err = capsys.readouterr()
    why = f'verifier.py not found in envs/{gym.name}'
    assert json.loads(out)['output'] == why if how else err.endswith(f'\nError: {why}\n')


def test_a_script_gets_json_too_if_the_answer_cannot_be_read(
    tmp_path: Path, gym: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / 'latin.py').write_bytes(b'\xe9')
    with preview_channel(tmp_path, 'docker') as channel:
        monkeypatch.setenv('DEEPGYM_BUILD_CHANNEL', channel)
        assert _cli('run', str(gym), '--solution', f'{tmp_path}/latin.py', '--json') == 2
    assert 'is not UTF-8 text' in json.loads(capsys.readouterr().out)['output']


def test_nor_does_it_name_a_folder_of_the_host(tmp_path: Path, gym: Path) -> None:
    """Also if the one for temporary files is a link, as on macOS."""
    (gym / 'verifier.py').touch()
    (gym / 'metadata.json').write_text('{"support_files": ["../helper.py"]}')
    (tmp_path / 'link').symlink_to(tmp_path)
    with pytest.raises(ValueError, match=r"^support file '../helper.py' .* under envs/task$"):
        run_answer(tmp_path / 'link' / 'envs' / 'task', 'x = 1\n', 'docker')


@pytest.mark.parametrize(
    ('name', 'own', 'first'),
    [
        ('ledger', 'envs/ledger', ''),
        ('my ledger', "'envs/my ledger'", ''),
        (
            'ledger',
            'envs/ledger',
            'First write envs/ledger/reference_actions.json, the episode that must score 1.0. ',
        ),
    ],
)
def test_a_multi_turn_gym_says_where_its_answers_go(
    name: str,
    own: str,
    first: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """With the command that this build takes, also if the gym needs another place to run."""
    gym = scaffold('ledger', 'multi-turn', tmp_path / 'envs')
    gym = gym.rename(gym.with_name(name))
    if first:
        (gym / 'reference_actions.json').unlink()
    with preview_channel(tmp_path, 'docker') as channel:
        monkeypatch.setenv('DEEPGYM_BUILD_CHANNEL', channel)
        assert _cli('run', str(gym), '--solution', 'mine') == 2
    said = capsys.readouterr().err
    assert (
        f'Error: {first}{name} is a multi-turn gym, which takes answers only as controls.' in said
    )
    assert f'wrong ones in {shlex.quote(f"envs/{name}/controls/must_fail/")} and' in said
    assert said.endswith(f'then run: deepgym qa {own} --mode docker\n')
