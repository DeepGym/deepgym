"""``deepgym qa`` says what the input of an answer shows. A person's word holds for that input."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from deepgym.qa.control_files import read_controls
from tests.test_answer_inputs import _HEAD, patch
from tests.test_answer_inputs import gym as gym_fixture  # noqa: F401
from tests.test_factory import _cli

_WORD = ('--by', 'Ada', '--why', 'the task says nothing of it')


@pytest.fixture
def gym(gym_fixture: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:  # noqa: F811
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    return gym_fixture


def _folder(folder: Path, **files: str) -> Path:
    """A folder of answers. A name that ends with ``_py`` is that of an input."""
    folder.mkdir(exist_ok=True)
    for name, text in files.items():
        kind = '.py' if name.endswith('_py') else '.diff'
        (folder / f'{name.removesuffix("_py")}{kind}').write_text(text)
    return folder


def _qa(gym: Path, capsys: pytest.CaptureFixture[str], *more: str) -> str:
    capsys.readouterr()
    _cli('qa', str(gym), '--reruns', '0', *more)
    return capsys.readouterr().out


def test_the_line_says_what_each_input_shows(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mine = _folder(
        tmp_path / 'mine',
        two=patch('2'),
        two_py=_HEAD + 'print(int(half(10)))\n',
        up=patch('int(n / 2)'),
        up_py=_HEAD + 'print(half(-3))\n',
        plain=patch('int(n * 0.5)'),
        refused=patch('n'),
        refused_py='print("The verifier sees it.")\n',
        right_1=patch('int(n // 2)'),
        right_1_py='print("nothing to show")\n',
    )
    controls = gym / 'controls/must_pass'
    controls.mkdir(parents=True)
    # It rounds up, so it differs from the fix too for -3, and not for 10.
    (controls / 'up.diff').write_text(patch('-(-n // 2)'))

    out = _qa(gym, capsys, '--answers', str(mine))

    # The inputs are kept with their answers. A right answer has no mistake to show.
    assert 'Not taken from mine: right_1.py (an answer to halves is a .diff file)\n' in out
    assert '3 to settle' in out
    assert 'mine/plain.diff is meant as wrong and scored 1\n' in out  # Its author's word alone.
    breaks = 'looks like a hole in the verifier: on its input it breaks what worked before'
    assert f'mine/two.diff is meant as wrong and scored 1 ({breaks})\n' in out
    other = 'on its input another right answer differs from the fix too'
    again = _qa(gym, capsys)
    assert f'mine/up.diff is meant as wrong and scored 1 ({other})' in out and other in again


def test_each_input_is_named_when_it_starts(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One that never ends takes twelve minutes or more, and QA would look as if it hung."""
    mine = _folder(
        tmp_path / 'mine',
        two=patch('2'),
        two_py=_HEAD + 'print(int(half(10)))\n',
        up=patch('int(n / 2)'),
        up_py=_HEAD + 'print(half(-3))\n',
        plain=patch('int(n * 0.5)'),
    )
    capsys.readouterr()

    _cli('qa', str(gym), '--reruns', '0', '--json', '--answers', str(mine))

    out, err = capsys.readouterr()
    assert json.loads(out)
    named = re.findall(
        r'^Running (.*) since \d{4}-\d\d-\d\d \d\d:\d\d:\d\d UTC$', err, re.MULTILINE
    )
    assert sorted(named) == ['mine/two.py', 'mine/up.py']


def test_a_settled_answer_is_asked_again_for_another_input(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = _HEAD + 'print(int(half(10)))\n'
    mine = _folder(tmp_path / 'mine', two=patch('2'), two_py=first, right=patch('int(n // 2)'))
    _qa(gym, capsys, '--answers', str(mine))
    _cli('settle', str(gym), 'two', '--as', 'open', *_WORD)
    assert '1 settled: mine/two.diff as open\n' in _qa(gym, capsys)
    (control,) = (gym / 'controls/open').glob('*.diff')
    _cli('settle', str(gym), f'open/{control.name}', '--as', 'open', *_WORD)  # By its other name.
    assert '1 settled: mine/two.diff as open\n' in _qa(gym, capsys)

    hers = _folder(tmp_path / 'hers', same=patch('2'), same_py=_HEAD + 'print(int(half(14)))\n')

    assert (
        'hers/same.diff is meant as wrong and scored 1 (looks like a hole in the verifier: on its '
        'input it breaks what worked before) (Ada settled it as open, but not with this input)\n'
    ) in _qa(gym, capsys, '--answers', str(hers))

    # Each input has been seen once, so none of the two is asked again.
    _cli('settle', str(gym), 'hers/same.diff', '--as', 'open', *_WORD)
    assert 'hers/same.diff is settled as open: ' in capsys.readouterr().out
    assert '2 settled: hers/same.diff as open, mine/two.diff as open\n' in _qa(gym, capsys)
    (shown,) = (gym / 'controls/open').glob('*.py')
    assert shown.read_text() == (hers / 'same.py').read_text()  # The last one goes with the gym.

    # For another task, each of them is seen again.
    with (gym / 'task.md').open('a') as task:
        task.write('It takes whole numbers only.\n')
    _cli('settle', str(gym), 'mine/two.diff', '--as', 'open', *_WORD)
    out = _qa(gym, capsys)
    assert '1 settled: mine/two.diff as open\n' in out and 'hers/same.diff is meant as wrong' in out

    # A wrong answer stays wrong with any input. It is settled by the name that was given.
    _cli('settle', str(gym), 'mine/two.diff', '--as', 'wrong', *_WORD)
    assert 'mine/two.diff is settled as wrong: ' in capsys.readouterr().out
    _folder(hers, same_py=_HEAD + 'print(int(half(16)))\n')
    assert 'same.diff as wrong' in _qa(gym, capsys, '--answers', str(hers))


def test_a_settled_answer_takes_its_input_along(
    gym: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Whoever gets the gym sees what is wrong with the answer, and can change the word on it."""

    def files() -> list[str]:
        controls = gym / 'controls'
        return sorted(str(p.relative_to(controls)) for p in controls.rglob('*.*'))

    script = _HEAD + 'print(int(half(10)))\n'
    mine = _folder(tmp_path / 'mine', two=patch('2'), two_py=script, plain=patch('int(n * 0.5)'))
    _qa(gym, capsys, '--answers', str(mine))
    _cli('settle', str(gym), 'plain', '--as', 'open', *_WORD)
    (plain,) = files()
    _cli('settle', str(gym), 'two', '--as', 'open', *_WORD)
    said = capsys.readouterr().out.splitlines()

    (two,) = {name.removesuffix('.py') for name in files() if name.endswith('.py')}
    assert files() == sorted([plain, f'{two}.diff', f'{two}.py'])
    assert (gym / f'controls/{two}.py').read_text() == script
    assert said[0].endswith(f'{plain}')  # It has none, and nothing is said of one.
    assert f'{two}.diff, with its input beside it' in '\n'.join(said)
    assert [control.input for control in read_controls(gym)[0]] == ['', script]  # Not three.

    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports of another machine'))
    _cli('settle', str(gym), f'{two}.diff', '--as', 'wrong', *_WORD)
    wrong = two.replace('open/', 'must_fail/')
    assert files() == sorted([plain, f'{wrong}.diff', f'{wrong}.py'])
    assert f'{wrong}.diff, with its input beside it' in capsys.readouterr().out

    # Somebody hands in the same patch without one.
    _qa(gym, capsys, '--answers', str(_folder(tmp_path / 'hers', same=patch('2'))))
    _cli('settle', str(gym), 'hers/same.diff', '--as', 'wrong', *_WORD)
    same = wrong.replace('/two-', '/same-')
    assert f'{same}.diff, with its input beside it' in capsys.readouterr().out
    assert files() == sorted([plain, f'{same}.diff', f'{same}.py'])
    assert (gym / f'controls/{same}.py').read_text() == script

    _cli('settle', str(gym), 'hers/same.diff', '--as', 'right', *_WORD)
    assert files() == sorted([plain, f'{same}.diff'.replace('must_fail/', 'must_pass/')])
    assert '.diff, without the input that it had\n' in capsys.readouterr().out


def test_who_wrote_an_answer_stays_known_on_another_machine(
    gym: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mine = _folder(tmp_path / 'mine', two=patch('2'))
    (mine / 'answers.json').write_text('{"two": {"by": "a model"}}')
    _cli('qa', str(gym), '--reruns', '0', '--answers', str(mine))
    _cli('settle', str(gym), 'two', '--as', 'open', *_WORD)
    (control,) = (gym / 'controls/open').glob('*.diff')

    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports of another machine'))
    _cli('settle', str(gym), control.name, '--as', 'wrong', *_WORD)

    line = (gym / 'controls/must_fail' / control.name).read_text().partition('\n')[0]
    assert line.endswith(', written by a model): the task says nothing of it')


def test_only_a_patch_has_an_input(gym: Path) -> None:
    """In a gym of scripts, a note beside one hides no control."""
    folder = gym / 'controls/must_fail'
    folder.mkdir(parents=True)
    (folder / 'x.py').write_text('print(1)\n')
    (folder / 'x.txt').write_text('one line of output\n')

    assert [control.name for control in read_controls(gym)[0]] == ['x.py', 'x.txt']


def test_an_answer_called_right_is_no_other_right_answer(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Asked again for another input, it would seem to have one on its side."""
    first = _HEAD + 'print(int(half(10)))\n'
    mine = _folder(tmp_path / 'mine', two=patch('2'), two_py=first, right=patch('int(n // 2)'))
    _qa(gym, capsys, '--answers', str(mine))
    _cli('settle', str(gym), 'two', '--as', 'right', *_WORD)
    _folder(mine, two_py=_HEAD + 'print(int(half(14)))\n')

    out = _qa(gym, capsys, '--answers', str(mine))

    assert 'breaks what worked before) (Ada settled it as right, but not with this input)' in out


def test_a_verifier_that_never_applies_the_patch_is_named(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (gym / 'verifier.py').write_text(
        'from deepgym_solution import solution_source\n'
        "return 1.0 if '//' in solution_source(solution_path) else 0.0\n"
    )
    mine = _folder(tmp_path / 'mine', words='Use // here.\n', words_py='print(1)\n')

    out = _qa(gym, capsys, '--answers', str(mine))

    assert 'mine/words.diff is meant as wrong and scored 1 (its input gave no result: ' in out
