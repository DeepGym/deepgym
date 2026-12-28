"""A changed verifier breaks on a wrong answer that it judged before, or does not end for it."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from tests import test_qa_answers, test_qa_marks, test_qa_marks_kept
from tests.test_factory import _cli
from tests.test_qa_answers import _FIVE, _SWAPPED, _ZERO, _answers
from tests.test_qa_marks import _since, _verifier

# The same fixtures, bound here so pytest finds them by name.
gym_fixture, gym = test_qa_answers.gym, test_qa_marks.gym
graded = test_qa_marks_kept.graded

_BREAKS = _verifier((2, 3), first="assert 'return 5' not in source, 'the parser knows no number'")


def _settle(gym: Path, name: str, word: str = 'wrong') -> None:
    assert _cli('settle', str(gym), name, '--as', word, '--by', 'Ada', '--why', 'It breaks.') == 0


def _asks(gym: Path, capsys: pytest.CaptureFixture[str], name: str) -> bool:
    """Whether QA is undecided for the settled answer *name*, and passes otherwise."""
    capsys.readouterr()
    code = _cli('qa', str(gym), '--reruns', '0')
    why = 'The verifier crashed handling the solution: AssertionError: the parser knows no number'
    said = f'these settled answers only end with an error: {name} ({why}). Let a case catch them. '
    asked = said in capsys.readouterr().out
    assert code == (2 if asked else 0)
    return asked


@pytest.fixture
def settled(gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> str:
    """The name of the control that a person made of an answer with full marks."""
    _since(gym, capsys, '--answers', str(_answers(tmp_path / 'mine', five=_FIVE)))
    _settle(gym, 'five')
    (control,) = (gym / 'controls/must_fail').iterdir()
    return f'must_fail/{control.name}'


@pytest.mark.parametrize('way_out', ['a case', 'a word'])
def test_a_settled_answer_that_is_not_judged_any_more_is_asked_about(
    way_out: str, gym: Path, settled: str, capsys: pytest.CaptureFixture[str]
) -> None:
    (gym / 'verifier.py').write_text(_BREAKS)

    assert _asks(gym, capsys, settled) and _asks(gym, capsys, settled)  # Nor is it forgotten.

    if way_out == 'a case':
        (gym / 'verifier.py').write_text(_verifier((2, 3), (4, 4)))
    else:
        _settle(gym, 'five')
    assert not _asks(gym, capsys, settled) and not _asks(gym, capsys, settled)


def test_a_better_reason_is_no_answer_to_what_nobody_has_asked(
    gym: Path, settled: str, capsys: pytest.CaptureFixture[str]
) -> None:
    _settle(gym, 'five')
    (gym / 'verifier.py').write_text(_BREAKS)
    _settle(gym, 'five')

    assert _asks(gym, capsys, settled)


def test_nor_to_what_a_case_has_answered_since(
    gym: Path, settled: str, capsys: pytest.CaptureFixture[str]
) -> None:
    (gym / 'controls/must_pass').mkdir()
    (gym / 'controls/must_pass/swapped.py').write_text(_SWAPPED)
    (gym / 'verifier.py').write_text(_BREAKS)
    assert _asks(gym, capsys, settled)
    (gym / 'verifier.py').write_text(_verifier((2, 3), (4, 4), one_way=True))
    assert _cli('qa', str(gym), '--reruns', '0') == 1  # It refuses the right answer now.
    _settle(gym, 'five')

    (gym / 'verifier.py').write_text(_BREAKS)

    assert _asks(gym, capsys, settled)


def test_without_a_change_nothing_is_asked(
    gym: Path,
    settled: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    graded: Callable[..., None],
) -> None:
    """A busy machine can keep an answer from its end too."""
    busy = Path(shutil.copytree(gym, tmp_path / 'busy'))
    (busy / 'verifier.py').write_text(_BREAKS)
    graded(busy)

    assert not _asks(gym, capsys, settled)


@pytest.mark.parametrize('first', ['wrong for an older task', 'open'])
def test_only_the_same_word_again_is_an_answer_to_that(
    first: str, gym: Path, settled: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Else nobody has said that its error is what is wrong with it."""
    if first == 'open':
        _settle(gym, 'five', 'open')
    (gym / 'verifier.py').write_text(_BREAKS)
    if first != 'open':
        (gym / 'task.md').write_text('Write `add(a, b)`, which returns their sum.\n')

    _settle(gym, 'five')
    assert _asks(gym, capsys, settled)

    _settle(gym, 'five')
    assert not _asks(gym, capsys, settled)


def test_an_answer_that_only_ever_crashed_is_not_asked_about(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """That is what is wrong with it."""
    _since(gym, capsys, '--answers', str(_answers(tmp_path / 'mine', crash='add = 1 / 0\n')))
    _settle(gym, 'crash')

    (gym / 'verifier.py').write_text(_verifier((2, 3), (4, 4)))

    assert not _asks(gym, capsys, '')


def test_a_control_that_nobody_has_settled_is_only_named(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Its author may mean the error."""
    (gym / 'controls/must_fail').mkdir(parents=True, exist_ok=True)
    (gym / 'controls/must_fail/zero.py').write_text(_ZERO)
    _since(gym, capsys, '--answers', str(_answers(tmp_path / 'mine', right_1=_SWAPPED)))

    breaks = "assert 'return 0' not in source, 'the parser knows no number'"
    (gym / 'verifier.py').write_text(_verifier((2, 3), first=breaks))

    assert _cli('qa', str(gym), '--reruns', '0') == 0
    out = capsys.readouterr().out
    assert 'as the verifier breaks on them or they do not end: must_fail/zero.py\n' in out
    assert ': repair: ' not in out
