"""Answers in controls/must_score/, whose score somebody knows before the verifier gives it."""

from __future__ import annotations

from pathlib import Path

import pytest

from deepgym.core import DeepGym, build_batch_result
from deepgym.factory.scaffold import scaffold
from deepgym.harbor import HarborEnvironment
from deepgym.models import RunResult, Trajectory
from deepgym.qa.answer_files import Answer
from deepgym.qa.control_files import read_controls
from deepgym.qa.controls import controls_check
from deepgym.qa.outage import QAClient
from deepgym.qa.settled import Word, settle, word_on
from deepgym.registry import load_environment_dir
from tests.test_qa_controls import _env, _folder
from tests.test_qa_no_verdict import _BROKE, _CRASHED, _FULL, _LOST, _ZERO, _judged

_POINTS = (
    'from deepgym_solution import load_solution\n'
    'double = load_solution(solution_path).double\n'
    "cases = [{'id': str(n), 'passed': double(n) == 2 * n} for n in range(20)]\n"
    "right = sum(case['passed'] for case in cases)\n"
    "return {'score': right / 20, 'passed': right == 20, 'details': f'{right} of 20', "
    "'cases': cases}\n"
)
"""A verifier that gives a twentieth for each case."""
_SLOW = _judged(0, 'solution_timeout')


def _points(right: int) -> str:
    """An answer that gets so many cases *right*."""
    return f'def double(n):\n    return 2 * n if n < {right} else None\n'


def _with(tmp_path: Path, *names: str) -> Path:
    """An env folder with answers of these *names* in must_score/, each of which is its name."""
    return _folder(tmp_path, {f'must_score/{name}': name for name in names})


def test_an_answer_that_gets_the_score_in_its_name_is_as_stated(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    folder = _folder(
        tmp_path,
        {
            'must_fail/eleven.py': _points(11),
            'must_score/0.5-0.7_Short but Right.py': _points(10),
            'must_score/0.6_first.py': _points(12),
            'must_score/0.6_second.py': f'# expect: 12 of 20\n{_points(12)}',
            'must_score/0_nothing.py': _points(0),
        },
    )

    check = controls_check(_env(_POINTS), folder, local_dg, runs=2)

    assert (check.status, check.details) == (
        'pass',
        '0 must_pass and 1 must_fail and 4 must_score controls, 2 runs each: every run as stated '
        '(must_fail/eleven.py scored 0.55; must_score/0.5-0.7_Short but Right.py scored 0.5; '
        'must_score/0.6_first.py scored 0.6; must_score/0.6_second.py scored 0.6; '
        'must_score/0_nothing.py scored 0)',
    )


def test_a_miss_names_the_file_the_score_it_got_and_the_one_it_has_to_get(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    folder = _folder(
        tmp_path,
        {
            'must_score/0.5-0.7_ours.py': _points(18),
            'must_score/0.6_less.py': _points(11),
            'must_score/0.6_more.py': _points(13),
            'must_score/0.6_right.py': _points(12),
            'must_score/0.6_says.py': f'# expect: 13 of 20\n{_points(12)}',
        },
    )

    check = controls_check(_env(_POINTS), folder, local_dg, runs=1)

    assert (check.status, check.details.split('; ')) == (
        'fail',
        [
            'must_score/0.5-0.7_ours.py: 1 of 1 runs wrong, the first scored 0.90, '
            'not 0.50 to 0.70: score 0.90 (18 of 20)',
            'must_score/0.6_less.py: 1 of 1 runs wrong, the first scored 0.55, not 0.60: '
            'score 0.55 (11 of 20)',
            'must_score/0.6_more.py: 1 of 1 runs wrong, the first scored 0.65, not 0.60: '
            'score 0.65 (13 of 20)',
            "must_score/0.6_says.py: 1 of 1 runs wrong, the first did not say '13 of 20': "
            'score 0.60 (12 of 20)',
        ],
    )


@pytest.mark.parametrize(
    ('name', 'hits', 'misses'),
    [
        # As many decimals as are written, and two at least.
        ('0.6_x.py', [0.6, sum([0.1] * 6), 0.604], [0.55, 0.59, 0.61, 0.65, 0, 1]),
        ('0.67_x.py', [2 / 3, 0.67], [0.66, 0.68, 0.6]),
        ('0.667_2_of_3.py', [2 / 3], [0.67, 0.66]),
        ('0.125_x.py', [1 / 8], [0.12, 0.13]),
        # Between two numbers either is right, whichever way somebody rounds.
        ('0.12_x.py', [1 / 8, 0.12], [0.13]),
        ('0.13_x.py', [1 / 8, 0.13], [0.12]),
        ('0.03_x.py', [7 / 200], [0.04]),
        ('0_x.py', [0], [0.01, 1]),
        ('1_x.py', [1], [0.99, 0]),
        # A range takes both of its ends, compared in the same way.
        ('0.5-0.7_x.py', [0.5, 0.6, sum([0.1] * 7)], [0.49, 0.71]),
        ('0.33-0.67_x.py', [1 / 3, 2 / 3], [0.32, 0.68]),
        ('0.5-0.667_x.py', [0.5, 2 / 3], [0.499, 0.668]),
        ('0.9-1_x.py', [0.9, 1], [0.89]),
    ],
)
def test_a_score_is_compared_as_it_is_written(
    tmp_path: Path, name: str, hits: list[float], misses: list[float]
) -> None:
    (control,), stray = read_controls(_with(tmp_path, name))

    assert not stray
    assert [score for score in [*hits, *misses] if control.worth.takes(score)] == hits
    # What is no hit never reads like one.
    assert str(control.worth) not in map(control.worth.shown, misses)


@pytest.mark.parametrize(
    'name',
    [
        'half_x.py',
        '1.4_x.py',
        '60_x.py',
        '-0.5_x.py',
        '0,6_x.py',
        '0.6.py',
        '0.6-x.py',
        '0.7-0.5_x.py',
        '0.5-1.2_x.py',
        '0.5-_x.py',
        # A range without its dash, which would pass for 0.5 alone.
        '0.5_0.7_x.py',
        '0.5_.7_x.py',
        # Hidden files, which nobody would miss.
        '.6_x.py',
        '.05_x.py',
        '.5-.7_x.py',
        # A folder for each score.
        '0.6/x.py',
        '.6/x.py',
    ],
)
def test_a_name_without_a_score_is_refused_with_the_forms_that_work(
    tmp_path: Path, local_dg: DeepGym, name: str
) -> None:
    check = controls_check(_env(_POINTS), _with(tmp_path, '0.6_y.py', name), local_dg, runs=1)

    assert check.status == 'fail'
    before, after = check.details.split('; ')
    assert before.startswith(f'controls/ holds must_score/{name.partition("/")[0]}')
    assert '0.6_y.py' not in before
    assert after.endswith(
        ' or in controls/must_score/ with its score, from 0 to 1, in front of its name, '
        'as in 0.6_NAME or 0.5-0.7_NAME'
    )


def test_what_an_editor_or_the_finder_leaves_beside_an_answer_is_no_answer(tmp_path: Path) -> None:
    beside = ('.0.6_x.py.swp', '._0.6_x.py', '.0_y.py.swp', '.DS_Store')

    controls, stray = read_controls(_with(tmp_path, '0.6_x.py', '0_y.py', *beside))

    assert ([control.name for control in controls], stray) == (['0.6_x.py', '0_y.py'], [])


def test_beside_a_patch_its_input_goes_by_the_same_name(tmp_path: Path) -> None:
    (control,), stray = read_controls(_with(tmp_path, '0.6_typo.diff', '0.6_typo.py'))

    assert (control.name, control.input, stray) == ('0.6_typo.diff', '0.6_typo.py', [])


@pytest.mark.parametrize(
    ('moved', 'word', 'kinds'),
    [
        # There it says the same as wrong, and more.
        ('must_zero/x.py', 'wrong', ['must_fail', 'must_zero']),
        ('must_score/0.5_x.py', 'wrong', ['must_fail', 'must_score']),
        ('must_score/0_x.py', 'wrong', ['must_fail', 'must_score']),
        ('must_score/0.5-1_x.py', 'wrong', ['must_fail', 'must_score']),
        # There it says something else than the last word.
        ('must_score/1.0_x.py', 'wrong', ['must_fail']),
        ('must_zero/x.py', 'right', ['must_pass']),
        ('must_score/0.5_x.py', 'right', ['must_pass']),
        ('must_zero/x.py', 'open', ['open']),
        ('must_score/0.5_x.py', 'open', ['open']),
    ],
)
def test_the_last_word_leaves_no_file_that_says_something_else(
    tmp_path: Path, moved: str, word: Word, kinds: list[str]
) -> None:
    """Somebody settled the answer, moved it once the task said more, and settles it again."""
    line = '# settled by Ada on 2027-01-01 (task 12345678, written by Bob): it says so\n'
    folder = _folder(tmp_path, {moved: f'{line}x'})
    assert word_on('x', 'The task.', read_controls(folder)[0]) is None  # So QA asks again.

    path = settle(folder, Answer(name='x.py', path=folder, text='x'), 'The task.', word, 'Ada', 'y')

    assert [control.kind for control in read_controls(folder)[0]] == kinds
    assert ', written by Bob): y\n' in path.read_text()


@pytest.mark.parametrize(
    ('name', 'runs', 'status', 'said'),
    [
        # An AI judge varies, and every run has to hit.
        ('0.5-0.7_x', [0.5, 0.61, 0.7], 'pass', 'must_score/0.5-0.7_x scored 0.5 to 0.7'),
        ('0.5-0.7_x', [0.5, 0.71, 0.8], 'fail', '2 of 3 runs wrong, the first scored 0.71, not'),
        # Nothing judged it.
        ('0.6_x', [0.6, _LOST], 'inconclusive', '1 of 2 runs not counted'),
        ('0.6_x', [0.6, _BROKE], 'inconclusive', '1 of 2 runs not counted'),
        ('0.6_x', [0.7, _LOST], 'fail', '1 of 2 runs wrong (1 not counted)'),
        ('0.6_x', [_BROKE, _BROKE], 'fail', 'the verifier judged the reference and broke on each'),
        # A crash is a judged 0.
        ('0.6_x', [_CRASHED], 'fail', 'the first scored 0.00, not 0.60'),
        ('0_x', [_CRASHED], 'pass', 'must_score/0_x scored 0'),
        # A slow machine stops a good answer too, but one that gets nothing may hang.
        ('0.6_x', [0.6, _SLOW], 'inconclusive', 'which a slow machine can cause too'),
        ('0.01-0.6_x', [_SLOW], 'inconclusive', 'which a slow machine can cause too'),
        ('0-0.6_x', [_SLOW], 'pass', 'must_score/0-0.6_x scored 0'),
        ('0_x', [_SLOW, _ZERO], 'pass', 'must_score/0_x scored 0'),
        ('0.9-1_x', [0.9, _FULL], 'pass', 'must_score/0.9-1_x scored 0.9 to 1'),
    ],
)
def test_every_run_has_to_get_it_and_one_that_proves_nothing_does_not_count(
    tmp_path: Path,
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    runs: list[float | RunResult],
    status: str,
    said: str,
) -> None:
    graded = [run if isinstance(run, RunResult) else _judged(run) for run in runs]
    monkeypatch.setattr(local_dg, 'run_batch', lambda *args: build_batch_result(graded, 0))

    check = controls_check(
        _env(_POINTS), _with(tmp_path, name), local_dg, runs=len(runs), reference_judged=True
    )

    assert check.status == status
    assert said in check.details


@pytest.mark.parametrize(('last', 'status'), [(0.5, 'pass'), (0.75, 'fail')])
def test_an_episode_has_a_score_too(
    tmp_path: Path,
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    last: float,
    status: str,
) -> None:
    gym = scaffold('gym', 'multi-turn', tmp_path)
    (gym / 'controls/must_zero/input_length.json').unlink()
    episode = (gym / 'reference_actions.json').read_text()
    _folder(gym, {'must_score/0.5_half.json': episode})
    scores = iter([0.5, last])
    monkeypatch.setattr(
        local_dg, 'run_episode', lambda *args: (Trajectory(), _judged(next(scores)))
    )

    check = controls_check(load_environment_dir(gym), gym, QAClient(local_dg), runs=2)

    assert check.status == status
    assert ('1 of 2 runs wrong, the first scored 0.75, not 0.50' in check.details) == (last != 0.5)


def test_a_script_for_a_harbor_task_has_a_score_too(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / 'instruction.md').write_text('Write two lines.')
    (tmp_path / 'task.toml').write_text('[environment]\ndocker_image = "fixture"\n')
    (tmp_path / 'tests').mkdir()
    (tmp_path / 'tests/test.sh').write_text('exit 1')
    _with(tmp_path, '0.5_one line.sh', '0.5_two lines.sh')
    graded = {'0.5_one line.sh': _judged(0.5), '0.5_two lines.sh': _FULL}
    monkeypatch.setattr(local_dg, 'run', lambda env, answer, **kwargs: graded[answer])
    env = load_environment_dir(tmp_path)
    assert isinstance(env, HarborEnvironment)

    check = controls_check(env, tmp_path, local_dg, runs=1)

    assert check.status == 'fail'
    assert check.details.startswith(
        'must_score/0.5_two lines.sh: 1 of 1 runs wrong, the first scored 1.00, not 0.50'
    )
    assert 'one line' not in check.details
