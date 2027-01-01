"""The commands that ``deepgym settle`` ends with, and the approval that ``deepgym check`` names,
run where the build of the gym ran. Without a build, those of ``settle`` run where the run was."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from deepgym.cli_mode import build_of
from deepgym.core import DeepGym
from deepgym.factory.approval import approval_check
from deepgym.registry import load_environment_dir
from deepgym.sandboxes import PROVIDERS
from deepgym.traces import write_trace
from tests.build_records import AGENT_CRASH, a_build, a_record, a_report
from tests.single_turn_support import single_turn
from tests.test_factory import _cli
from tests.test_settle import _FIVE, _WORD
from tests.test_settle import gym as gym  # As the fixtures of the settled answers have it.
from tests.test_settle import gym_fixture as gym_fixture


@pytest.fixture(autouse=True)
def claude(monkeypatch: pytest.MonkeyPatch) -> None:
    """Claude Code is installed, so that the last line names the repair."""
    monkeypatch.setattr('deepgym.cli_settle.shutil.which', lambda name: f'/bin/{name}')


def _built(gym: Path, mode: str, **more: str) -> None:
    where = {'mode': mode, 'unsafe_local_qa': mode == 'local'}
    a_build(a_report('pass'), gym='sums', gym_path=str(gym), **where, **more)


def _said(gym: Path, capsys: pytest.CaptureFixture[str], *answers: str) -> str:
    capsys.readouterr()
    assert _cli('settle', str(gym), *(answers or ['mine/five.py']), '--as', 'wrong', *_WORD) == 0
    return capsys.readouterr().out


@pytest.mark.parametrize(
    ('mode', 'qa', 'repair'),
    [
        ('local', '', ' --mode local --unsafe-local-qa'),  # QA is local unless told otherwise.
        ('docker', ' --mode docker', ' --mode docker'),
        ('e2b', ' --mode e2b', ' --mode e2b'),
    ],
)
def test_they_keep_the_mode_of_the_build(
    gym: Path, capsys: pytest.CaptureFixture[str], mode: str, qa: str, repair: str
) -> None:
    _built(gym, mode)

    approval, said = approval_check(gym).details, _said(gym, capsys)

    assert f'\nNext: deepgym qa {gym}{qa}\n' in said
    assert said.endswith(f': deepgym build --repair {gym} --agent claude --headless{repair}\n')
    assert approval.startswith(f'not approved yet: deepgym qa {gym}{qa} --approve --by NAME once')


@pytest.mark.parametrize('mode', ['local', 'daytona', *PROVIDERS])
def test_without_a_build_they_run_where_the_model_did(
    gym: Path,
    tmp_path: Path,
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
) -> None:
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path / 'traces'))
    trace, _ = single_turn(local_dg, load_environment_dir(gym), _FIVE)
    there = trace.provenance.model_copy(update={'provider': mode})
    write_trace(trace)  # The first was here, and a sandbox has all that it needs.
    write_trace(trace.model_copy(update={'trace_id': 'ab' * 16, 'provenance': there}))

    said = _said(gym, capsys, trace.trace_id, 'ab' * 16)

    where = '' if mode == 'local' else f' --mode {mode}'
    assert f', then: deepgym qa {gym}{where}\n' in said
    assert said.endswith(f': deepgym build --repair {gym} --agent claude --headless{where}\n')


def test_qa_does_not_get_the_consent_that_only_a_build_takes() -> None:
    built = a_record(mode='docker', unsafe_local_qa=True)

    assert built.where == ['--mode', 'docker', '--unsafe-local-qa']
    assert built.where_for_qa == ['--mode', 'docker']


def test_a_copy_of_the_gym_and_a_later_build_of_it_count_too(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A person takes the gym out of the folder of the build. A repair is a build as well."""
    _built(gym, 'docker')
    mine = shutil.copytree(gym, tmp_path / 'my own' / 'sums')

    assert f"\nNext: deepgym qa '{mine}' --mode docker\n" in (said := _said(mine, capsys))
    assert said.endswith(' --headless --mode docker\n')

    _built(mine, 'local')

    assert _said(mine, capsys).endswith(' --headless --mode local --unsafe-local-qa\n')


def test_a_gym_that_was_moved_is_known_by_the_copy_in_the_workspace(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The agent's own copy stays there when a person takes the gym out of the folder of the build
    for good. Without it nothing is left to know the gym by."""
    workspace = tmp_path / 'deepgym-build-1'
    shutil.copytree(gym, workspace / 'envs' / 'sums')
    _built(gym, 'docker', workspace=str(workspace))
    mine = shutil.move(gym, tmp_path / 'taken')

    assert f'\nNext: deepgym qa {mine} --mode docker\n' in (said := _said(mine, capsys))
    assert said.endswith(' --headless --mode docker\n')

    shutil.rmtree(workspace)

    assert f'\nNext: deepgym qa {mine}\n' in (said := _said(mine, capsys))
    assert said.endswith(f' --repair {mine} --agent claude --headless\n')


def test_the_build_of_another_gym_says_nothing_of_this_one(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = shutil.copytree(gym, tmp_path / 'other')
    (other / 'verifier.py').write_text('return 1.0\n')
    _built(other, 'local')
    _built(tmp_path / 'gone', 'local')
    a_build(AGENT_CRASH)  # It delivered no gym at all.

    assert _said(gym, capsys).endswith(f' --repair {gym} --agent claude --headless\n')
    assert build_of(tmp_path) is None  # It holds no grader, and that of a gym that is gone is none.
