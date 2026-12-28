"""What ``deepgym qa`` holds a change of a verifier against, and when it says nothing of one."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym.cli_marks import hold
from deepgym.qa import run_qa
from deepgym.qa.marks import Marks
from tests import test_qa_answers, test_qa_marks
from tests.test_factory import _cli
from tests.test_qa_answers import _FIVE, _SWAPPED, _ZERO, _answers
from tests.test_qa_marks import _GONE, _numbered, _since, _verifier

# The same fixtures, bound here so pytest finds them by name.
gym_fixture, gym = test_qa_answers.gym, test_qa_marks.gym


@pytest.fixture
def graded(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Let the next runs of QA grade in another folder than the one they are for, or *edit* that one
    before they end. Without an argument they do neither."""

    def let(there: Path | None = None, edit: Callable[[], object] = lambda: None) -> None:
        def run(target: Path, *more: object) -> object:
            report = run_qa(there or target, *more)
            edit()
            return report

        monkeypatch.setattr('deepgym.qa.run_qa', run)

    return let


def test_an_answer_that_came_since_is_held_against_the_verifier_that_graded_it_first(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _since(gym, capsys, '--answers', str(_answers(tmp_path / 'mine', right_1=_SWAPPED)))
    _since(gym, capsys, '--answers', str(_answers(tmp_path / 'hers', five=_FIVE)))

    (gym / 'verifier.py').write_text(_verifier((2, 3), (4, 4)))

    assert _since(gym, capsys)[1:] == [
        'Wrong answers that had full marks and have less now: hers/five.py',
        'Right answers that still have full marks: 1',
    ]


def test_a_note_from_before_inputs_were_kept_still_counts(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _since(gym, capsys, '--answers', str(_answers(tmp_path / 'mine', five=_FIVE)))
    (note,) = (tmp_path / 'reports').glob('*.answers/.marks')
    kept = json.loads(note.read_text())
    assert (kept.pop('inputs'), kept.pop('unsteady')) == ({}, False)
    note.write_text(json.dumps(kept))

    (gym / 'verifier.py').write_text(_verifier((4, 4)))

    assert 'Cases that are gone: 2 and 3' in _since(gym, capsys)


def test_a_gym_that_is_changed_while_qa_runs_is_held_against_nothing(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], graded: Callable[..., None]
) -> None:
    mine = _answers(tmp_path / 'mine', zero=_ZERO, right_1=_SWAPPED)
    _since(gym, capsys, '--answers', str(mine))

    graded(edit=lambda: (gym / 'verifier.py').write_text(_verifier((2, 3), one_way=True)))
    _cli('qa', str(gym), '--reruns', '0')
    assert 'Changed while QA ran: verifier.py. Run it again to see' in capsys.readouterr().out

    graded()
    lost = 'Right answers that lost their full marks: mine/right_1.py'
    assert _since(gym, capsys)[1:] == [lost]


def test_a_run_on_a_busy_machine_hides_no_loss_and_wins_nothing(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], graded: Callable[..., None]
) -> None:
    """Whether it is the first on one state of the gym or the last before a change."""
    busy = Path(shutil.copytree(gym, tmp_path / 'busy'))
    (busy / 'verifier.py').write_text(_verifier((2, 3), one_way=True))
    graded(busy)
    mine = _answers(tmp_path / 'mine', zero=_ZERO, right_1=_SWAPPED)
    assert _since(gym, capsys, '--answers', str(mine)) == []
    graded()
    assert _since(gym, capsys) == []
    graded(busy)
    assert _since(gym, capsys) == []

    graded()
    (gym / 'task.md').write_text('Write `add(a, b)`, which returns their sum.\n')
    assert _since(gym, capsys)[1:] == ['Right answers that still have full marks: 1']

    (gym / 'verifier.py').write_text(_verifier((2, 3), one_way=True))
    lost = 'Right answers that lost their full marks: mine/right_1.py'
    assert _since(gym, capsys)[1:] == [lost]


def test_a_run_in_which_the_reference_fails_forgets_no_input(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], graded: Callable[..., None]
) -> None:
    """That can be a busy machine too, and then nobody knows the cases."""
    (gym / 'verifier.py').write_text(_numbered((2, 3), (4, 4)))
    busy = Path(shutil.copytree(gym, tmp_path / 'busy'))
    (busy / 'verifier.py').write_text(_numbered((2, 3)).replace('== a + b,', '== a + b + 1,'))
    _since(gym, capsys, '--answers', str(_answers(tmp_path / 'mine', right_1=_SWAPPED)))
    graded(busy)
    assert _since(gym, capsys) == []

    graded()
    (gym / 'verifier.py').write_text(_numbered((2, 3), (0, 1)))
    assert f'Inputs {_GONE}: 1, such as 4 and 4' in _since(gym, capsys)


def test_a_repaired_copy_fails_until_the_repair_costs_nothing(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], graded: Callable[..., None]
) -> None:
    def said(code: int) -> str:
        assert _cli('qa', str(gym), '--reruns', '0') == code
        return capsys.readouterr().out

    (gym / 'verifier.py').write_text(_verifier((2, 3), (4, 4)))
    _since(gym, capsys, '--answers', str(_answers(tmp_path / 'mine', right_1=_SWAPPED)))
    (note,) = (tmp_path / 'reports').glob('*.answers/.marks')
    hold(gym, Marks.model_validate_json(note.read_text()))

    # As long as it is what it was, only a busy machine can cost it something.
    busy = Path(shutil.copytree(gym, tmp_path / 'busy'))
    (busy / 'verifier.py').write_text(_verifier((2, 3), (4, 4), one_way=True))
    graded(busy)
    assert ': repair: ' not in said(2)

    graded()
    (gym / 'verifier.py').write_text(_verifier((2, 3), (0, 1)))
    assert ': repair: cases that are gone: 4 and 4. Keep the old cases ' in said(1)

    (gym / 'verifier.py').write_text(_verifier((2, 3), (4, 4), (0, 1)))
    (note.parent / 'mine/right_1.py').unlink()
    gone = 'answers that are not there any more, or were changed: mine/right_1.py\n'
    assert f': repair: {gone}' in said(1)


def test_answers_that_come_while_a_repair_goes_on_are_held_against_what_graded_them_first(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _since(gym, capsys, '--answers', str(_answers(tmp_path / 'mine', five=_FIVE)))
    (gym / 'verifier.py').write_text(_verifier((2, 3), (1, 4)))  # Its hole is still open.
    hers = _answers(tmp_path / 'hers', six=_FIVE.replace('5', '5 if a < 4 else 6'), right=_SWAPPED)
    _since(gym, capsys, '--answers', str(hers))

    (gym / 'verifier.py').write_text(_verifier((2, 3), (1, 4), (4, 4), one_way=True))

    assert _since(gym, capsys) == [
        'this has changed: verifier.py. New cases: 2',
        'Wrong answers that had full marks and have less now: hers/six.py, mine/five.py',
        'Right answers that lost their full marks: hers/right.py',
    ]


def test_an_answer_that_is_not_there_any_more_is_named(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Else nobody would see how a verifier that refuses a right answer came to pass."""
    control = gym / 'controls/must_pass/other_way.py'
    control.parent.mkdir(parents=True)
    control.write_text(_SWAPPED)
    other = _SWAPPED.replace('b + a', 'sum((a, b))')
    mine = _answers(tmp_path / 'mine', zero=_ZERO, right_1=other)
    _since(gym, capsys, '--answers', str(mine))
    _cli('settle', str(gym), 'right_1', '--as', 'open', '--by', 'Ada', '--why', 'x')

    (gym / 'verifier.py').write_text(_verifier((2, 3), one_way=True))
    control.unlink()

    gone = 'Answers that are not there any more, or were changed: must_pass/other_way.py'
    assert _since(gym, capsys)[1:] == [gone]  # And not a word on the one that is open.


def test_a_control_that_qa_does_not_get_to_is_not_called_gone(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    control = gym / 'controls/must_pass/other_way.py'
    control.parent.mkdir(parents=True)
    control.write_text(_SWAPPED)
    _since(gym, capsys, '--answers', str(_answers(tmp_path / 'mine', zero=_ZERO)))
    (gym / 'reference_solution.py').write_text(f'import a_package_that_nobody_has\n{_FIVE}')

    assert _since(gym, capsys) == ['this has changed: reference_solution.py']


def test_an_answer_that_was_left_open_counts_again_once_the_task_says_more(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (gym / 'verifier.py').write_text(_verifier((2, 3), one_way=True))
    _since(gym, capsys, '--answers', str(_answers(tmp_path / 'mine', right_1=_SWAPPED)))
    _cli('settle', str(gym), 'right_1', '--as', 'open', '--by', 'Ada', '--why', 'x')

    (gym / 'task.md').write_text('Write `add(a, b)`, which returns the sum in any way.\n')
    (gym / 'verifier.py').write_text(_verifier((2, 3)))

    won = 'Right answers that had less and have full marks now: mine/right_1.py'
    assert _since(gym, capsys)[1:] == [won]  # By its author's word, as nobody's holds now.


def test_of_two_gyms_it_names_the_one_that_has_changed(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = Path(shutil.copytree(gym, tmp_path / 'other'))
    for folder in (gym, other):
        _since(folder, capsys, '--answers', str(_answers(tmp_path / 'mine', five=_FIVE)))
    (other / 'verifier.py').write_text(_verifier((2, 3), (4, 4)))
    capsys.readouterr()

    _cli('qa', str(gym), str(other), '--reruns', '0')

    told = [line for line in capsys.readouterr().out.splitlines() if ' had full marks ' in line]
    assert told == ['other: Wrong answers that had full marks and have less now: mine/five.py']


def test_for_a_set_and_with_json_it_is_said_too(
    gym: Path, tmp_path: Path, registry_cache: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A pass renews what the next change is held against, so a case that is gone is said now."""
    other = Path(shutil.copytree(gym, tmp_path / 'other'))
    (other / 'metadata.json').write_text('{"name": "other"}')
    assert _cli('register', str(gym), str(other), '--as', 'pair') == 0
    _since(gym, capsys, '--answers', str(_answers(tmp_path / 'mine', zero=_ZERO)))

    (gym / 'verifier.py').write_text(_verifier((4, 4)))
    _cli('qa', 'pair', '--reruns', '0')
    assert 'sums: Cases that are gone: 2 and 3\n' in capsys.readouterr().out

    (gym / 'verifier.py').write_text(_verifier((2, 3)))
    _cli('qa', str(gym), '--reruns', '0', '--json')
    said = capsys.readouterr()
    assert 'Cases that are gone: 4 and 4\n' in said.err
    assert json.loads(said.out)[0]['status'] == 'pass'


def test_kept_answers_and_controls_of_one_name_stay_apart(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    kept = _answers(tmp_path / 'must_fail', x=_FIVE)
    (gym / 'controls/must_fail').mkdir(parents=True)
    (gym / 'controls/must_fail/x.py').write_text(_ZERO)
    _since(gym, capsys, '--answers', str(kept))

    (gym / 'verifier.py').write_text(_verifier((2, 3), (1, 4)))

    still = 'Wrong answers that still have full marks: must_fail/x.py'
    assert _since(gym, capsys)[1:] == [still]


def test_what_does_not_grade_is_no_change_and_costs_no_report(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _since(gym, capsys, '--answers', str(_answers(tmp_path / 'mine', five=_FIVE)))
    (gym / '.DS_Store').touch()  # As the Finder leaves in a folder that it has shown.
    (gym / '__pycache__').mkdir()
    (gym / '__pycache__/verifier.pyc').touch()
    assert _since(gym, capsys) == []

    (gym / 'verifier.py').write_text(_verifier((2, 3), (4, 4)))
    (gym / 'notes.txt').touch(mode=0)
    _since(gym, capsys)  # The report comes, whatever can be said of the change.


def test_without_kept_answers_nothing_is_said_and_json_stays_json(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _since(gym, capsys) == []
    (gym / 'verifier.py').write_text(_verifier((2, 3), (4, 4)))
    assert _since(gym, capsys) == [] and not [*(tmp_path / 'reports').rglob('.marks')]

    _cli('qa', str(gym), '--answers', str(_answers(tmp_path / 'mine', five=_FIVE)))
    (gym / 'verifier.py').write_text(_verifier((2, 3)))
    capsys.readouterr()
    _cli('qa', str(gym), '--reruns', '0', '--json')
    (report,) = json.loads(capsys.readouterr().out)
    assert report['status'] == 'inconclusive'
