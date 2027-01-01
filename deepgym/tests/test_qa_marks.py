"""After a change of a verifier, ``deepgym qa`` says what that did to the answers that it keeps."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.test_factory import _cli
from tests.test_qa_answers import _FIVE, _SWAPPED, _ZERO, _answers
from tests.test_qa_answers import gym as gym_fixture  # noqa: F401


def _verifier(*sums: tuple[int, int], one_way: bool = False, first: str = '') -> str:
    """One that tries these *sums*, a case each, and knows *one_way* to write the answer if so. The
    line *first* runs before them, and knows the *source* of the answer."""
    return (
        'from deepgym_solution import load_solution, solution_source\n'
        'source = solution_source(solution_path)\n'
        f'{first}\n'
        'add = load_solution(solution_path).add\n'
        f"known = {not one_way} or 'b + a' not in source\n"
        "cases = [{'id': f'{a} and {b}', 'passed': known and add(a, b) == a + b, 'actual_summary': "
        f'repr(add(a, b))}} for a, b in {[*sums]!r}]\n'
        "passed = all(case['passed'] for case in cases)\n"
        "return {'score': float(passed), 'passed': passed, 'details': '', 'cases': cases}\n"
    )


@pytest.fixture
def gym(gym_fixture: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:  # noqa: F811
    """A gym that pays ``mine/five.py``, which its author means as wrong."""
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    (gym_fixture / 'verifier.py').write_text(_verifier((2, 3)))
    return gym_fixture


def _since(gym: Path, capsys: pytest.CaptureFixture[str], *more: str) -> list[str]:
    """What QA says of the change, without its time."""
    capsys.readouterr()
    _cli('qa', str(gym), '--reruns', '0', *more)
    out = capsys.readouterr().out
    assert '\nReport saved: ' in out  # It came to its end.
    assert 'Changed while QA ran' not in out
    started = re.search(r'^Since \d{4}-\d\d-\d\d \d\d:\d\d UTC (this has changed: .*)', out, re.M)
    if not started:
        return []
    told = re.split('\n(?:What to settle, |This pass means )', out[started.start(1) :])[0]
    return told.splitlines()  # The rest is on what is left to do.


def test_a_repair_says_what_it_did(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mine = _answers(tmp_path / 'mine', five=_FIVE, zero=_ZERO, right_1=_SWAPPED)
    assert _since(gym, capsys, '--answers', str(mine)) == []
    _cli('settle', str(gym), 'five', '--as', 'wrong', '--by', 'Ada', '--why', 'x')
    (control,) = (gym / 'controls/must_fail').iterdir()  # No change of what grades.
    assert _since(gym, capsys) == []

    (gym / 'verifier.py').write_text(_verifier((2, 3), (4, 4), (0, 1)))
    (gym / 'cases.txt').write_text('two more')
    done = [
        'this has changed: cases.txt, verifier.py. New cases: 2',
        f'Wrong answers that had full marks and have less now: must_fail/{control.name}',
        'Right answers that still have full marks: 1',
    ]
    assert _since(gym, capsys) == done
    assert _since(gym, capsys) == []  # It passed, so the next change is held against this one.


def test_a_repair_that_does_harm_says_so_until_that_is_mended(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (gym / 'verifier.py').write_text(_verifier((2, 3), (4, 4)))
    mine = _answers(tmp_path / 'mine', five=_FIVE, zero=_ZERO, right_1=_SWAPPED)
    _since(gym, capsys, '--answers', str(mine))

    (gym / 'verifier.py').write_text(_verifier((0, 0), one_way=True))
    harm = [
        'this has changed: verifier.py. New cases: 1',
        'Wrong answers that had less and have full marks now: mine/zero.py',
        'Right answers that lost their full marks: mine/right_1.py',
        'Cases that are gone: 2 and 3, 4 and 4',
    ]
    assert _since(gym, capsys) == harm
    assert _since(gym, capsys) == harm

    (gym / 'verifier.py').write_text(_verifier((2, 3), (4, 4)))
    assert _since(gym, capsys) == []


def test_a_verifier_that_was_too_strict_is_mended(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (gym / 'verifier.py').write_text(_verifier((2, 3), one_way=True))
    _since(gym, capsys, '--answers', str(_answers(tmp_path / 'mine', right_1=_SWAPPED)))

    (gym / 'verifier.py').write_text(_verifier((2, 3)))

    assert _since(gym, capsys) == [
        'this has changed: verifier.py',
        'Right answers that had less and have full marks now: mine/right_1.py',
    ]


def test_a_repair_without_effect_does_not_read_like_a_success(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (gym / 'verifier.py').write_text(_verifier((2, 3), one_way=True))
    _since(gym, capsys, '--answers', str(_answers(tmp_path / 'mine', five=_FIVE, right_1=_SWAPPED)))

    (gym / 'verifier.py').write_text(_verifier((2, 3), (1, 4), one_way=True))

    assert _since(gym, capsys) == [
        'this has changed: verifier.py. New cases: 1',
        'Right answers that still have less than full marks: mine/right_1.py',
        'Wrong answers that still have full marks: mine/five.py',
    ]


def test_a_right_answer_that_gets_no_verdict_any_more_has_lost_its_marks(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (gym / 'metadata.json').write_text('{"name": "sums", "timeout": 2}')
    _since(gym, capsys, '--answers', str(_answers(tmp_path / 'mine', right_1=_SWAPPED)))

    waits = "import time; time.sleep(60 if 'b + a' in source else 0)"
    (gym / 'verifier.py').write_text(_verifier((2, 3), first=waits))

    assert _since(gym, capsys) == [
        'this has changed: verifier.py',
        'Right answers that lost their full marks: mine/right_1.py',
    ]


def test_an_answer_that_has_a_score_of_its_own_is_neither_gone_nor_right_nor_wrong(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One in must_score/ can get full marks within its range, and that is no harm."""
    (gym / 'verifier.py').write_text(_verifier((2, 3), one_way=True))
    for name, answer in {'must_fail/zero.py': _ZERO, 'must_score/0-1_any.py': _SWAPPED}.items():
        control = gym / 'controls' / name
        control.parent.mkdir(parents=True)
        control.write_text(answer)
    other = _SWAPPED.replace('b + a', 'sum((a, b))')
    _since(gym, capsys, '--answers', str(_answers(tmp_path / 'mine', right_1=other)))

    (gym / 'controls/must_fail/zero.py').rename(gym / 'controls/must_score/0_zero.py')
    (gym / 'verifier.py').write_text(_verifier((2, 3)))

    assert _since(gym, capsys)[1:] == ['Right answers that still have full marks: 1']


def test_a_case_that_only_the_reference_gets_to_is_not_gone(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A verifier can stop at the first case that fails, and here each kept answer is wrong."""

    def stops_early(*sums: tuple[int, int]) -> str:
        cut = (
            "went = [case['passed'] for case in cases]\n"
            'cases = cases[: [*went, False].index(False) + 1]\n'
        )
        return _verifier(*sums).replace('passed = all(', f'{cut}passed = all(')

    (gym / 'verifier.py').write_text(stops_early((2, 3), (1, 4)))
    _since(gym, capsys, '--answers', str(_answers(tmp_path / 'mine', five=_FIVE)))

    (gym / 'verifier.py').write_text(stops_early((4, 4), (2, 3), (1, 4)))

    assert _since(gym, capsys) == [
        'this has changed: verifier.py. New cases: 1',
        'Wrong answers that had full marks and have less now: mine/five.py',
    ]


def test_the_cases_of_a_verifier_that_names_none_any_more_are_gone(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (gym / 'verifier.py').write_text(_verifier((2, 3), (1, 4)))
    _since(gym, capsys, '--answers', str(_answers(tmp_path / 'mine', five=_FIVE)))

    silent = _verifier((2, 3), (4, 4)).replace(", 'cases': cases}", '}')
    (gym / 'verifier.py').write_text(silent)

    assert _since(gym, capsys) == [
        'this has changed: verifier.py',
        'Wrong answers that had full marks and have less now: mine/five.py',
        'Cases that are gone: 1 and 4, 2 and 3',
    ]


_GONE = 'that are gone from the numbered cases, or have another text there now'
_UNSTEADY = (
    'The numbered cases name other inputs from run to run, so nobody can say whether one is gone'
)


def _numbered(*sums: tuple[int, int], seed: str = "''") -> str:
    """The same verifier without names for its cases. *seed* is what each run adds to an input."""
    words = f"{{**case, 'id': f'case_{{i}}', 'input_summary': case['id'] + {seed}}}"
    renamed = f'cases = [{words} for i, case in enumerate(cases)]\n'
    return _verifier(*sums).replace('passed = all(', f'{renamed}passed = all(')


@pytest.mark.parametrize(
    ('seed', 'said'),
    [
        ("''", [f'Inputs {_GONE}: 1, such as 4 and 4']),
        ("str(__import__('random').random())", [_UNSTEADY]),
    ],
    ids=['alike in each run', 'drawn without a seed'],
)
def test_a_case_with_the_number_of_one_that_is_gone_does_not_hide_it(
    seed: str, said: list[str], gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (gym / 'verifier.py').write_text(_numbered((2, 3), (4, 4), seed=seed))
    _since(gym, capsys, '--answers', str(_answers(tmp_path / 'mine', right_1=_SWAPPED)))

    (gym / 'verifier.py').write_text(_numbered((2, 3), (0, 1), (1, 1), seed=seed))

    changed, _, *more = _since(gym, capsys)
    assert changed == 'this has changed: verifier.py. New cases: 1'
    assert more == said


@pytest.mark.parametrize('slip', ['breaks', 'refuses its own reference'])
def test_a_verifier_with_a_slip_says_nothing_of_its_cases(
    slip: str, gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """It may never get to them."""
    _since(gym, capsys, '--answers', str(_answers(tmp_path / 'mine', five=_FIVE)))
    wrong = _verifier((4, 4), first='solution_souce' if slip == 'breaks' else '')
    (gym / 'verifier.py').write_text(wrong.replace('== a + b,', '== a + b + 1,'))

    assert [line for line in _since(gym, capsys) if 'ases' in line] == []
