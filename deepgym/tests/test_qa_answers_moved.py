"""The answers that ``deepgym qa`` keeps for a gym are found when its folder was moved or copied."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from deepgym import cli_answers
from deepgym.factory.scaffold import scaffold
from tests.test_factory import _cli
from tests.test_qa_answers import _FIVE, _REPAIRED, _answers
from tests.test_qa_answers import gym as gym_fixture  # noqa: F401

_FOUR = 'def add(a, b):\n    return 4\n'
_ASKED = 'mine/five.py is meant as wrong and scored 1'


@pytest.fixture
def gym(gym_fixture: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:  # noqa: F811
    """A gym with an answer that nobody has settled."""
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    mine = _answers(tmp_path / 'mine', five=_FIVE)
    assert _cli('qa', str(gym_fixture), '--reruns', '0', '--answers', str(mine)) == 2
    return gym_fixture


def _qa(gym: Path, capsys: pytest.CaptureFixture[str], *more: str) -> str:
    capsys.readouterr()
    _cli('qa', str(gym), '--reruns', '0', *more)
    return capsys.readouterr().out


def test_a_moved_gym_brings_its_answers_along(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Edited in place first, which its path tells, and graded so.
    (gym / 'task.md').write_text('Add two numbers.\n')
    assert _ASKED in _qa(gym, capsys)
    (tmp_path / 'sold').mkdir()
    moved = gym.rename(tmp_path / 'sold/adds')

    out = _qa(moved, capsys)

    (place,) = (tmp_path / 'reports').glob('adds-*.answers')
    assert f'Answers that were kept for {gym} count here too: mine\n' in out
    assert f'Graded too: the answers in {place}\n' in out
    assert _ASKED in out
    (moved / 'task.md').write_text('Add two numbers, please.\n')
    again = _qa(moved, capsys)
    assert _ASKED in again and 'count here too' not in again


def test_deleted_answers_of_a_moved_gym_stay_away(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    moved = gym.rename(tmp_path / 'adds')
    assert _ASKED in _qa(moved, capsys)
    shutil.rmtree(next((tmp_path / 'reports').glob('adds-*.answers')))

    assert 'mine/five.py' not in _qa(moved, capsys)


def test_a_gym_that_comes_back_finds_its_question(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """As on a branch where it was moved and its verifier repaired, when that is left again."""
    main = Path(shutil.copytree(gym, tmp_path / 'main'))
    moved = gym.rename(tmp_path / 'adds')
    assert _ASKED in _qa(moved, capsys)
    (moved / 'verifier.py').write_text(_REPAIRED)
    assert 'answers: 1 meant as wrong, with less: ' in _qa(moved, capsys)

    shutil.rmtree(moved)
    out = _qa(main.rename(gym), capsys)

    assert _ASKED in out


def test_a_copied_gym_leaves_the_original_its_answers(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    copy = Path(shutil.copytree(gym, tmp_path / 'copy'))

    # The copy gets answers of its own before anybody asks for the old ones.
    hers = _answers(tmp_path / 'hers', four=_FOUR)
    out = _qa(copy, capsys, '--answers', str(hers))

    assert f'Answers that were kept for {gym} count here too: mine\n' in out
    assert _ASKED in out and 'hers/four.py scored 0' in out
    original = _qa(gym, capsys)
    assert _ASKED in original and 'hers/' not in original
    (place,) = (tmp_path / 'reports').glob('copy-*.answers')
    for folder in place.glob('[!.]*'):
        shutil.rmtree(folder)
    assert 'answers: ' not in _qa(copy, capsys)  # Nor do they come back from the original.


def test_another_gym_gets_none_of_them(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = Path(shutil.copytree(gym, tmp_path / 'other/sums'))
    (other / 'task.md').write_text('Subtract.\n')

    out = _qa(other, capsys)

    assert 'mine/five.py' not in out and 'which is gone' not in out
    shutil.rmtree(gym)  # A folder of another name is no sign that it was moved.
    assert 'which is gone' not in _qa(other.rename(tmp_path / 'other/differences'), capsys)


def test_a_new_version_in_the_old_place_brings_its_question(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The place has answers already, those of the version before."""
    before = Path(shutil.copytree(gym, tmp_path / 'gyms/sums'))
    (before / 'task.md').write_text('An older version.\n')
    _qa(before, capsys, '--answers', str(_answers(tmp_path / 'older/mine', four=_FOUR)))
    shutil.rmtree(before)
    gym.rename(before)

    out = _qa(before, capsys)

    assert f'Answers that were kept for {gym} count here too: mine-2\n' in out
    assert 'mine-2/five.py is meant as wrong and scored 1' in out
    assert 'mine/four.py scored 0' in out
    assert 'count here too' not in _qa(before, capsys)


@pytest.mark.parametrize('name', ['a_copy', 'z_copy'])  # Found before the original or after it.
def test_a_copy_with_a_question_of_its_own_keeps_it_when_it_moves(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    """The original is still there and holds the same."""
    copy = Path(shutil.copytree(gym, tmp_path / name))
    _qa(copy, capsys, '--answers', str(_answers(tmp_path / 'hers', constant=_FIVE)))

    out = _qa(copy.rename(tmp_path / 'moved'), capsys)

    assert 'hers/constant.py is meant as wrong and scored 1' in out
    assert _ASKED in out and 'mine-2' not in out  # What both had is asked once.
    assert 'hers' not in _qa(gym, capsys).partition('answers: ')[2]


def test_a_copy_that_takes_the_place_of_the_original_brings_its_question(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    copy = Path(shutil.copytree(gym, tmp_path / 'copy'))
    _qa(copy, capsys, '--answers', str(_answers(tmp_path / 'hers', constant=_FIVE)))
    _qa(gym, capsys)
    shutil.rmtree(gym)

    out = _qa(copy.rename(gym), capsys)

    assert f'Answers that were kept for {copy} count here too: hers\n' in out
    assert 'hers/constant.py is meant as wrong and scored 1' in out


def test_one_bad_note_stops_no_other_gym(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (note,) = (tmp_path / 'reports').glob('*.answers/.gym')
    note.write_bytes(b'\xff')
    other = Path(shutil.copytree(gym, tmp_path / 'other'))

    out = _qa(other, capsys)

    assert f'{note} could not be read' in out
    assert 'Environments: 1 passed' in out


def test_a_gym_that_was_moved_and_changed_gets_a_hint(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / 'sold').mkdir()
    moved = gym.rename(tmp_path / 'sold/sums')
    (moved / 'task.md').write_text('Add two numbers.\n')
    (place,) = (tmp_path / 'reports').glob('*.answers')

    out = _qa(moved, capsys)

    assert f'Answers are kept for {gym}, which is gone. If this is that environment, ' in out
    assert f'give them again: --answers {place}/mine\n' in out
    out = _qa(moved, capsys, '--answers', str(place / 'mine'))
    assert _ASKED in out and 'which is gone' not in out


def test_the_hint_comes_beside_other_answers_too(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = Path(shutil.copytree(gym, tmp_path / 'gyms/sums'))
    (before / 'task.md').write_text('An older version.\n')
    _qa(before, capsys, '--answers', str(_answers(tmp_path / 'older', four=_FOUR)))
    shutil.rmtree(before)
    (gym.rename(before) / 'task.md').write_text('A sentence more.\n')

    assert f'Answers are kept for {gym}, which is gone. ' in _qa(before, capsys)


def test_a_question_in_the_place_of_a_gym_that_takes_no_answers_is_named(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shutil.rmtree(gym)
    scaffold('sums', 'multi-turn', tmp_path)

    assert 'sums: answers: sums takes no answers from a folder: ' in _qa(gym, capsys)


def test_an_environment_that_takes_no_answers_is_not_looked_at(
    gym: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreadable(*_: object) -> str:
        raise ValueError('a file of it cannot be read')

    monkeypatch.setattr(cli_answers, 'environment_sha256', unreadable)

    assert cli_answers.kept(scaffold('episodes', 'multi-turn', tmp_path)) == ((), [])
