"""The commands that ``deepgym settle`` ends with run where the build of the gym ran."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from deepgym.cli_mode import build_of
from tests.build_records import AGENT_CRASH, a_build, a_report
from tests.test_factory import _cli
from tests.test_settle import _WORD
from tests.test_settle import gym as gym  # As the fixtures of the settled answers have it.
from tests.test_settle import gym_fixture as gym_fixture


@pytest.fixture(autouse=True)
def claude(monkeypatch: pytest.MonkeyPatch) -> None:
    """Claude Code is installed, so that the last line names the repair."""
    monkeypatch.setattr('deepgym.cli_settle.shutil.which', lambda name: f'/bin/{name}')


def _built(gym: Path, mode: str) -> None:
    where = {'mode': mode, 'unsafe_local_qa': mode == 'local'}
    a_build(a_report('pass'), gym='sums', gym_path=str(gym), **where)


def _said(gym: Path, capsys: pytest.CaptureFixture[str]) -> str:
    capsys.readouterr()
    assert _cli('settle', str(gym), 'mine/five.py', '--as', 'wrong', *_WORD) == 0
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

    said = _said(gym, capsys)

    assert f'\nNext: deepgym qa {gym}{qa}\n' in said
    assert said.endswith(f': deepgym build --repair {gym} --agent claude --headless{repair}\n')


def test_a_copy_of_the_gym_and_a_later_build_of_it_count_too(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A person takes the gym out of the folder of the build. A repair is a build as well."""
    _built(gym, 'docker')
    mine = shutil.copytree(gym, tmp_path / 'my own' / 'sums')

    assert _said(mine, capsys).endswith(' --headless --mode docker\n')

    _built(mine, 'local')

    assert _said(mine, capsys).endswith(' --headless --mode local --unsafe-local-qa\n')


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
