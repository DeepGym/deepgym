"""What ``deepgym qa`` holds a changed gym against goes along when its folder is moved or copied."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest

from tests import repair_stand_in, test_builder
from tests.repair_stand_in import NUMBERS, Agent, repaired, settled, verifier
from tests.test_factory import _cli

pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.
# The same fixtures, bound here so pytest finds them by name.
gym_fixture, gym = repair_stand_in.gym_fixture, repair_stand_in.gym
agent, hole = repair_stand_in.agent, repair_stand_in.hole


@pytest.fixture(params=[True, False], ids=['answers kept', 'none kept'])
def answers(
    request: pytest.FixtureRequest, hole: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> bool:
    """Whether any are kept for the gym. Whoever gets it from somebody else has none."""
    if not request.param:
        monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports of another machine'))
    return request.param


_BREAKS = verifier(first="assert 'return 2\\n' not in source, 'it knows no number'")
_DROPS_A_CASE = verifier(NUMBERS.replace('four', '4'))
_COST = ': repair: cases that are gone: four. '


def _qa(gym: Path, capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    """Its exit code, and what it said."""
    capsys.readouterr()
    return _cli('qa', str(gym), '--reruns', '0'), capsys.readouterr().out


def _asks(gym: Path, hole: str, capsys: pytest.CaptureFixture[str]) -> bool:
    """Whether QA is undecided for the settled answer *hole*, and passes otherwise."""
    code, out = _qa(gym, capsys)
    asked = f'these settled answers only end with an error: {hole} (' in out
    assert code == (2 if asked else 0)
    return asked


def _repaired(gym: Path, capsys: pytest.CaptureFixture[str]) -> Path:
    """The copy that the agent left, whose repair does not count."""
    assert repaired(gym) == 1
    return Path(re.search(r'^Gym: (.*)$', capsys.readouterr().out, re.M)[1])


def _taken(gym: Path, to: Path, how: str) -> Path:
    return gym.rename(to) if how == 'moved' else Path(shutil.copytree(gym, to))


@pytest.mark.parametrize('how', ['moved', 'copied'])
def test_a_question_goes_along_and_so_does_its_answer(
    how: str, gym: Path, hole: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (gym / 'verifier.py').write_text(_BREAKS)
    assert _asks(gym, hole, capsys)
    there = _taken(gym, tmp_path / 'thirds', how)
    assert _asks(there, hole, capsys)

    settled(there, hole)

    assert not _asks(there, hole, capsys) and not _asks(there, hole, capsys)
    if how == 'moved':
        assert not _asks(there.rename(gym), hole, capsys)
        return
    assert _asks(gym, hole, capsys)  # They are two gyms now.
    # What was said last counts for one more.
    assert not _asks(_taken(gym, tmp_path / 'halves_too', 'copied'), hole, capsys)


def test_a_gym_that_comes_back_as_it_was_has_its_question_still(
    gym: Path, hole: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """As on a branch where it was moved and its verifier repaired, when that is left again."""
    (gym / 'verifier.py').write_text(_BREAKS)
    assert _asks(gym, hole, capsys)
    main = _taken(gym, tmp_path / 'main', 'copied')
    there = _taken(gym, tmp_path / 'thirds', 'moved')
    assert _asks(there, hole, capsys)
    (there / 'verifier.py').write_text(verifier())
    assert not _asks(there, hole, capsys)

    shutil.rmtree(there)

    assert _asks(main.rename(gym), hole, capsys)


def test_a_repaired_copy_fails_there_too_until_the_repair_costs_nothing(
    answers: bool, gym: Path, agent: Agent, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    agent.writes({'verifier.py': _DROPS_A_CASE})
    there = _repaired(gym, capsys).rename(tmp_path / 'thirds')

    for _ in range(2):
        code, out = _qa(there, capsys)
        assert code == 1 and _COST in out

    (there / 'verifier.py').write_text(verifier())
    assert _qa(there, capsys)[0] == 0


def test_what_a_person_has_taken_over_is_held_against_no_other_copy(
    answers: bool, gym: Path, agent: Agent, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """They accept so that a case is gone. Where answers are kept, the last run of their own gym
    counts, and says it."""
    agent.writes({'verifier.py': _DROPS_A_CASE})
    copy = _repaired(gym, capsys)
    shutil.copytree(copy, gym, dirs_exist_ok=True)

    code, out = _qa(gym, capsys)

    assert code == 0 and ': repair: ' not in out
    assert ('\nCases that are gone: four\n' in out) == answers
    for how in ('copied', 'moved'):
        assert _qa(_taken(gym, tmp_path / how, how), capsys)[0] == 0
    assert _qa(copy, capsys)[0] == 1


def test_only_the_copy_is_held_that_an_agent_left_as_it_was(
    gym: Path, hole: str, agent: Agent, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each holds the same at first. A person may take a case out of their own, or of its copy."""
    agent.writes({})
    left = _repaired(gym, capsys)
    there = _taken(gym, tmp_path / 'thirds', 'copied')
    assert _qa(there, capsys)[0] == 1  # The hole is open there too.

    for folder, code in ((there, 0), (left, 1)):
        (folder / 'verifier.py').write_text(_DROPS_A_CASE)
        assert _qa(folder, capsys)[0] == code


def test_marks_that_nobody_can_read_stop_no_run(
    gym: Path, hole: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (gym / 'verifier.py').write_text(verifier())
    (note,) = (tmp_path / 'reports').glob('*.answers/.marks')
    note.write_text('{')

    assert _qa(_taken(gym, tmp_path / 'thirds', 'copied'), capsys)[0] == 0
    assert _qa(gym, capsys)[0] == 0
