"""``deepgym qa ENV --answers FOLDER``: answers that somebody wrote without seeing the verifier."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.factory.scaffold import scaffold
from deepgym.models import Environment
from deepgym.qa.answers import _NO_MORE, answers_check
from deepgym.registry import load_environment_dir
from tests.test_factory import _cli

_ADD = 'def add(a, b):\n    return a + b\n'
_SWAPPED = 'def add(a, b):\n    return b + a\n'
_FIVE = 'def add(a, b):\n    return 5\n'
_ZERO = 'def add(a, b):\n    return 0\n'
_SAYS = """
cases = [{'id': 'sums', 'passed': ok, 'error': 'another sum'}]
return {'score': float(ok), 'passed': ok, 'cases': cases}
"""
_VERIFIER = f"""
from deepgym_solution import load_solution, solution_source
ok = 'b + a' not in solution_source(solution_path)  # It knows one way to write it,
ok = ok and load_solution(solution_path).add(2, 3) == 5  # and tries one sum.
{_SAYS}"""
_REPAIRED = f"""
from deepgym_solution import load_solution
add = load_solution(solution_path).add
ok = (add(2, 3), add(4, 4)) == (5, 8)
{_SAYS}"""


@pytest.fixture
def gym(tmp_path: Path) -> Path:
    folder = tmp_path / 'sums'
    folder.mkdir()
    (folder / 'task.md').write_text('Write `add(a, b)`, which returns the sum.\n')
    (folder / 'verifier.py').write_text(_VERIFIER)
    (folder / 'reference_solution.py').write_text(_ADD)
    (folder / 'metadata.json').write_text('{"name": "sums"}')
    return folder


def _answers(folder: Path, **answers: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in answers.items():
        (folder / f'{name}.py').write_text(text)
    return folder


def _env(gym: Path) -> Environment:
    env = load_environment_dir(gym)
    assert isinstance(env, Environment)
    return env


def test_where_the_author_and_the_verifier_disagree_a_person_has_to_settle_it(
    gym: Path, tmp_path: Path, local_dg: DeepGym
) -> None:
    mine = _answers(tmp_path / 'mine', five=_FIVE, right_1=_SWAPPED, zero=_ZERO)
    hers = _answers(tmp_path / 'hers', right=_ADD)

    check = answers_check(_env(gym), [mine, hers], local_dg)

    assert (check.status, check.details) == (
        'inconclusive',
        '2 to settle, as the verifier does not see them as meant:\n'
        '    mine/five.py is meant as wrong and scored 1\n'
        '    mine/right_1.py is meant as right and scored 0\n'
        '  1 meant as right, with full marks: hers/right.py\n'
        '  1 meant as wrong, with less: mine/zero.py scored 0',
    )
    assert check.reason == (
        '2 to settle, as the verifier does not see them as meant: mine/five.py, mine/right_1.py'
    )
    assert list(check.graded) == [
        'mine/five.py',
        'mine/right_1.py',
        'mine/zero.py',
        'hers/right.py',
    ]


def test_answers_that_score_as_their_author_says_pass(
    gym: Path, tmp_path: Path, local_dg: DeepGym
) -> None:
    mine = _answers(tmp_path / 'mine', right=_ADD)

    check = answers_check(_env(gym), [mine], local_dg)

    assert (check.status, check.details) == (
        'pass',
        f'1 meant as right, with full marks: mine/right.py\n  {_NO_MORE}',
    )


def test_the_name_of_an_answer_says_how_it_is_meant(
    gym: Path, tmp_path: Path, local_dg: DeepGym
) -> None:
    names = {'right': _ADD, 'right_12': _ADD, 'right-3-by-hand': _ADD, 'not_right': _ZERO}

    check = answers_check(_env(gym), [_answers(tmp_path / 'mine', **names)], local_dg)

    assert check.details == (
        '3 meant as right, with full marks: mine/right-3-by-hand.py, mine/right.py, '
        'mine/right_12.py\n  1 meant as wrong, with less: mine/not_right.py scored 0\n'
        f'  {_NO_MORE}'
    )


@pytest.mark.parametrize('name', ['Right_1', 'right1', 'right_shift', 'rightmost'])
def test_a_name_that_can_mean_both_is_refused(
    gym: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
) -> None:
    """Taken for wrong, a right answer that the verifier refuses would be no question."""
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    mine = _answers(tmp_path / 'mine', zero=_ZERO, **{name: _SWAPPED})

    assert _cli('qa', str(gym), '--answers', str(mine)) == 2

    assert f'mine/{name}.py can be meant as right or as wrong. Name a ' in capsys.readouterr().err
    assert not (tmp_path / 'reports').exists()


@pytest.mark.parametrize(
    ('error_type', 'said'),
    [
        ('patch_apply_failed', 'that did not apply or run, which shows nothing'),
        ('solution_error', 'that did not apply or run, which shows nothing'),
        ('sandbox_error', 'without a verdict'),
    ],
)
def test_an_answer_that_was_not_judged_is_no_evidence(
    gym: Path, tmp_path: Path, local_dg: DeepGym, error_type: str, said: str
) -> None:
    failure = {'score': 0.0, 'passed': False, 'details': 'WHY', 'error_type': error_type}
    (gym / 'verifier.py').write_text(
        "if 'return 0' in open(solution_path).read():\n    return " + repr(failure) + '\n'
        'return 1.0\n'
    )
    mine = _answers(tmp_path / 'mine', zero=_ZERO)

    check = answers_check(_env(gym), [mine], local_dg)

    assert check.status == 'inconclusive'
    assert check.details.startswith(f'1 {said}: mine/zero.py (')

    beside = _answers(tmp_path / 'mine', right=_ADD)
    more = answers_check(_env(gym), [beside], local_dg)

    # A patch that does not apply is the author's slip. A lost run could have shown anything.
    assert more.status == ('inconclusive' if error_type == 'sandbox_error' else 'pass')
    assert said in more.details


def test_the_zero_of_a_slow_machine_shows_nothing(
    gym: Path, tmp_path: Path, local_dg: DeepGym
) -> None:
    late = {'score': 0.0, 'passed': False, 'details': '', 'error_type': 'solution_timeout'}
    (gym / 'verifier.py').write_text(f'return {late!r}\n')
    mine = _answers(tmp_path / 'mine', right=_ADD, zero=_ZERO)

    check = answers_check(_env(gym), [mine], local_dg)

    lost, idle = check.details.split('\n  ')
    assert lost.startswith('1 without a verdict: mine/right.py (')
    assert idle.startswith('1 that did not apply or run, which shows nothing: mine/zero.py (')


def test_a_typo_is_not_caught_by_the_verifier(tmp_path: Path, local_dg: DeepGym) -> None:
    env = _env(scaffold('cents', 'function', tmp_path))
    mine = _answers(
        tmp_path / 'mine',
        empty='',
        crashes_later='def to_cents(amount):\n    return int(amount) * 100\n',
        raises='def to_cents(amount):\n    raise KeyError(amount)\n',
        right='import nowhere\n',
        typo='def to_cents(amount)\n    return 0\n',
        zero='def to_cents(amount):\n    return 0\n',
    )

    details = answers_check(env, [mine], local_dg).details

    # Whether a right one that ends so is its author's slip or the verifier's, a person has to see.
    _, settle, idle, caught = details.split('\n  ')
    assert settle == (
        '  mine/right.py is meant as right and scored 0 (solution failed to load: '
        "ModuleNotFoundError: No module named 'nowhere')"
    )
    # Both got a case right, so they ran.
    assert caught == (
        '2 meant as wrong, with less: mine/crashes_later.py scored 0, mine/zero.py scored 0'
    )
    assert idle == (
        '3 that did not apply or run, which shows nothing: '
        'mine/empty.py (solution does not define a function named to_cents), '
        'mine/raises.py (raised KeyError: "\'0\'"), '
        "mine/typo.py (solution failed to load: SyntaxError: expected ':' (solution.py, line 1))"
    )


def test_a_part_of_the_marks_shows_that_an_answer_ran(
    gym: Path, tmp_path: Path, local_dg: DeepGym
) -> None:
    partly = {'score': 0.5, 'passed': False, 'details': '', 'error_type': 'solution_error'}
    (gym / 'verifier.py').write_text(f'return {partly!r}\n')

    check = answers_check(_env(gym), [_answers(tmp_path / 'mine', zero=_ZERO)], local_dg)

    assert check.details == f'1 meant as wrong, with less: mine/zero.py scored 0.5\n  {_NO_MORE}'


def test_the_command_keeps_the_answers_until_the_verifier_agrees(
    gym: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    mine = _answers(tmp_path / 'mine', five=_FIVE, right_1=_SWAPPED)
    (mine / 'notes.txt').write_text('Ask Ada.')

    def status(*more: str) -> dict[str, str]:
        _cli('qa', str(gym), '--reruns', '0', '--json', *more)
        (report,) = json.loads(capsys.readouterr().out)
        return {check['name']: check['status'] for check in report['checks']}

    assert 'answers' not in status()
    assert status('--answers', str(mine))['answers'] == 'inconclusive'
    assert status()['answers'] == 'inconclusive'  # Nobody has to give them again.

    (gym / 'verifier.py').write_text(_REPAIRED)
    assert status()['answers'] == 'pass'
    _cli('qa', str(gym), '--reruns', '0')  # A pass shows what it rests on.
    assert 'sums: answers: 1 meant as right, with full marks: mine/' in capsys.readouterr().out

    (mine / 'right_1.py').unlink()
    _answers(mine, right_2=_FIVE)
    _cli('qa', str(gym), '--reruns', '0', '--answers', str(mine))
    out = capsys.readouterr().out
    assert 'mine/right_2.py is meant as right and scored 0' in out
    assert 'No longer kept from mine: right_1.py\n' in out  # The folder counts as it is now.
    assert 'mine/right_1.py' not in out
    assert 'Meant as wrong: five.py\nMeant as right: right_2.py\n' in out
    assert 'Not taken from mine: notes.txt (an answer to sums is a .py file)' in out


def test_two_folders_of_one_name_are_both_kept(
    gym: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    (tmp_path / 'bob').mkdir()
    bobs = _answers(tmp_path / 'bob/mine', zero=_ZERO)
    for folder in (_answers(tmp_path / 'mine', five=_FIVE), bobs, bobs):
        _cli('qa', str(gym), '--reruns', '0', '--answers', str(folder))

    out = capsys.readouterr().out.rpartition('Answers kept in ')[2]

    assert 'mine/five.py is meant as wrong and scored 1' in out
    assert '1 meant as wrong, with less: mine-2/zero.py scored 0' in out


def test_an_answer_that_another_one_replaces_is_named(
    gym: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Somebody else may have written it to the same path. The question goes with the old one."""
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    mine = _answers(tmp_path / 'mine', one=_FIVE, two=_ZERO)
    assert _cli('qa', str(gym), '--reruns', '0', '--answers', str(mine)) == 2
    assert 'No longer kept' not in capsys.readouterr().out

    _answers(mine, one=_ZERO)
    assert _cli('qa', str(gym), '--reruns', '0', '--answers', str(mine)) == 0

    assert 'No longer kept from mine: one.py as it was\n' in capsys.readouterr().out


def test_the_answers_belong_to_the_folder_by_whatever_name(
    gym: Path,
    tmp_path: Path,
    registry_cache: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    _cli('register', str(gym))
    mine = _answers(tmp_path / 'mine', five=_FIVE)
    assert _cli('qa', str(gym), '--reruns', '0', '--answers', str(mine)) == 2

    assert _cli('qa', 'local/sums', '--reruns', '0') == 2

    out = capsys.readouterr().out.rpartition('Using the folder ')[2] or ''
    assert 'local/sums: answers: 1 to settle' in out
    (place,) = (tmp_path / 'reports').glob('sums-*.answers')
    assert f'Graded too: the answers in {place}\n' in out  # Whoever reads it can find them.
    row = next(line for line in out.splitlines() if line.startswith('local/sums '))
    assert row.split().count('?') == 1  # The table shows which check is undecided.
    shutil.rmtree(gym)
    assert _cli('qa', 'local/sums', '--reruns', '0') == 2
    assert 'local/sums: load: ' in capsys.readouterr().out  # Its answers are no reason to stop.


def test_one_of_deepgyms_own_goes_by_its_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))

    _cli('qa', 'coin_change', '--reruns', '0', '--answers', str(_answers(tmp_path / 'm', a=_ZERO)))

    assert (tmp_path / 'reports/coin_change.answers/m/a.py').is_file()


def test_the_kept_folder_can_be_given_too(
    gym: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / 'disk').mkdir()
    (tmp_path / 'reports').symlink_to(tmp_path / 'disk')  # As /tmp is a link on macOS.
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    mine = _answers(tmp_path / 'mine', zero=_ZERO)
    _cli('qa', str(gym), '--answers', str(mine))
    (place,) = (tmp_path / 'reports').glob('sums-*.answers/mine')
    _answers(place, one=_FIVE)
    capsys.readouterr()

    _cli('qa', str(gym), '--answers', str(place))

    assert 'Meant as wrong: one.py, zero.py\n' in capsys.readouterr().out
    assert [path.name for path in place.parent.glob('[!.]*')] == ['mine']
    assert [path.name for path in sorted(place.glob('*.py'))] == ['one.py', 'zero.py']
    _cli('qa', str(gym), '--answers', str(mine))  # It still counts as the folder it came from.
    assert 'No longer kept from mine: one.py\n' in capsys.readouterr().out
    (place / 'zero.py').unlink()
    _cli('qa', str(gym))
    assert 'answers: ' not in capsys.readouterr().out


@pytest.mark.skipif(os.geteuid() == 0, reason='root lists any folder')
def test_kept_answers_that_cannot_be_read_are_no_pass(
    gym: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    _cli('qa', str(gym), '--answers', str(_answers(tmp_path / 'mine', zero=_ZERO)))
    (place,) = (tmp_path / 'reports').glob('sums-*.answers/mine')
    capsys.readouterr()
    place.chmod(0)
    try:
        assert _cli('qa', str(gym)) == 2
    finally:
        place.chmod(0o700)

    assert 'Permission denied' in capsys.readouterr().err


@pytest.mark.parametrize(
    ('names', 'said'),
    [
        (['sums', 'episodes', '--answers', 'mine'], '--answers needs exactly one environment'),
        (['sums', 'episodes', '--second-ai', 'claude'], '--second-ai needs exactly one env'),
        (['sums', '--answers', 'nowhere'], 'nowhere is not a folder'),
        (['sums', '--answers', 'empty'], 'empty holds no answer: a .py file for each'),
        (['episodes', '--answers', 'mine'], 'episodes is a multi-turn gym, which takes answers '),
    ],
)
def test_the_command_says_why_it_takes_no_answers(
    gym: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    names: list[str],
    said: str,
) -> None:
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    monkeypatch.chdir(tmp_path)
    scaffold('episodes', 'multi-turn', tmp_path)
    _answers(tmp_path / 'mine', zero=_ZERO)
    (tmp_path / 'empty').mkdir()

    assert _cli('qa', *names) == 2

    assert said in capsys.readouterr().err
    assert not (tmp_path / 'reports').exists()  # Nothing ran, and nothing was kept.


def test_the_agent_of_a_build_gives_no_answers(
    gym: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """It wrote the verifier, and what it leaves with its report would stand there as asked for."""
    monkeypatch.setenv('DEEPGYM_BUILD_CHANNEL', str(tmp_path / '.deepgym-preview'))

    for more in (
        ['--answers', str(_answers(tmp_path / 'mine', zero=_ZERO))],
        ['--second-ai', 'claude'],
    ):
        assert _cli('qa', str(gym), *more) == 2

        assert (
            'In a build (DEEPGYM_BUILD_CHANNEL is set), use deepgym qa ' in capsys.readouterr().err
        )
