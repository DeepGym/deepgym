"""What ``deepgym qa`` gives a person to settle an answer that has an input."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from deepgym.qa.answer_inputs import ANSWER, FIX, OLD, Printed, Shown
from deepgym.qa.answer_questions import Question, questions
from tests.test_answer_inputs import _HEAD, patch
from tests.test_answer_inputs import gym as gym_fixture  # noqa: F401
from tests.test_factory import _cli

_WORD = ('--by', 'Ada', '--why', 'the task says nothing of it')


@pytest.fixture
def gym(gym_fixture: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:  # noqa: F811
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    return gym_fixture


def _folder(folder: Path, said: object, **files: str) -> Path:
    folder.mkdir(exist_ok=True)
    (folder / 'answers.json').write_text(json.dumps(said))
    for name, text in files.items():
        kind = '.py' if name.endswith('_py') else '.diff'
        (folder / f'{name.removesuffix("_py")}{kind}').write_text(text)
    return folder


def _qa(gym: Path, capsys: pytest.CaptureFixture[str], *more: str) -> str:
    capsys.readouterr()
    _cli('qa', str(gym), '--reruns', '0', *more)
    return capsys.readouterr().out


def test_a_person_gets_what_the_input_prints_and_who_agrees(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    said = {
        'two': {
            'mistake': 'It is always 2.\x1b[2J',
            'sentence': 'half(n) returns a whole number,\n  rounded down',
        },
        'up.diff': {'mistake': 'It rounds up.', 'sentence': 'It never rounds up.'},
        'right_1': {'way': 'by hand'},
        'gone\x1b[2J': {'mistake': 'Nobody finds this one.'},
    }
    mine = _folder(
        tmp_path / 'mine',
        said,
        two=patch('2'),
        two_py=_HEAD + 'print("same")\nprint(int(half(10)))\n',
        up=patch('int(n / 2)'),
        up_py=_HEAD + 'print(half(-3))\n',
        right_1=patch('int(n // 2)'),
        right_1_py='print("nothing to show")\n',
        plain=patch('int(n * 0.5)'),
    )
    (gym / 'controls/must_pass').mkdir(parents=True)
    (gym / 'controls/must_pass/even.diff').write_text(patch('(n - n % 2) // 2'))

    out = _qa(gym, capsys, '--answers', str(mine))

    # The inputs and the words are kept too. A right answer has no mistake to show.
    assert 'Not taken from mine: right_1.py (an answer to halves is a .diff file)\n' in out
    assert 'Named in answers.json, but not here: gone\\x1b[2J\n' in out
    # What is wrong with each is on the screen too, below its name.
    assert (
        '    mine/two.diff is meant as wrong and scored 1 (looks like a hole in the verifier: on '
        'its input it breaks what worked before)\n'
        '      What is wrong with it, by its author: It is always 2.\\x1b[2J\n'
        '      The sentence of the task that it breaks, by its author: '
        '"half(n) returns a whole number, rounded down"\n'
        '    mine/up.diff is meant as wrong and scored 1 (looks like a hole in the verifier, if '
        'the task asks for what its input shows)\n'
    ) in out
    (path,) = (tmp_path / 'reports').glob('*.questions.txt')
    assert f'What to settle, with what is known of each answer: {path}\n' in out
    kept = next((tmp_path / 'reports').glob('*.answers')) / 'mine'
    head, plain, two, up = path.read_text().split('\n## ')
    assert head.startswith('# To settle for halves\n')
    # One without an input has the word of its author alone.
    assert plain.split('\n\n', 1) == [
        'mine/plain.diff is meant as wrong and scored 1',
        f'The answer: {kept}/plain.diff\n',
    ]
    assert two.split('\n\n', 1)[1] == (
        'What is wrong with it, by its author: It is always 2.\\x1b[2J\n'
        'The sentence of the task that it breaks, by its author: '
        '"half(n) returns a whole number, rounded down"\n'
        'Its input prints this, with the fix (-) and with the answer (+):\n\n'
        '      same\n    - 5\n    + 2\n\n'
        'Prints the same as the fix: the code before the fix, mine/right_1.diff, '
        'controls/must_pass/even.diff.\n'
        'Only this answer differs, so it looks like a hole in the verifier.\n'
        f'The answer: {kept}/two.diff\nIts input: {kept}/two.py\n'
    )
    assert 'by its author, though it is not there word for word: "It never rounds up."' in up
    assert 'Prints something else: the code before the fix.\n' in up

    _cli('settle', str(gym), 'two', '--as', 'open', *_WORD)
    _cli('settle', str(gym), 'up', '--as', 'open', *_WORD)
    _cli('settle', str(gym), 'plain', '--as', 'open', *_WORD)
    assert 'What to settle' not in _qa(gym, capsys)
    assert not path.exists()


def test_a_settled_answer_that_does_the_same_is_named_beside_the_question(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mine = _folder(tmp_path / 'mine', {}, two=patch('2'), right=patch('int(n // 2)'))
    _qa(gym, capsys, '--answers', str(mine))
    _cli('settle', str(gym), 'two', '--as', 'open', *_WORD)
    (control,) = (gym / 'controls/open').iterdir()

    # Somebody else hands in the same idea, on a number of his own.
    script = _HEAD + 'print(int(half(12)))\n'
    hers = _folder(tmp_path / 'hers', {}, also=patch('2 * 1'), also_py=script)
    out = _qa(gym, capsys, '--answers', str(hers))

    hole = 'looks like a hole in the verifier: on its input'
    assert f'hers/also.diff is meant as wrong and scored 1 ({hole}' in out
    (path,) = (tmp_path / 'reports').glob('*.questions.txt')
    who = f'controls/open/{control.name} (which Ada settled as open)'
    assert f'Prints the same as this answer: {who}.\n' in path.read_text()


def test_an_earlier_word_and_a_refused_right_answer_say_where_to_look(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    said = {'right': {'way': 'It leaves out 4.'}}
    mine = _folder(tmp_path / 'mine', said, two=patch('2'), right=patch('n // 2 if n != 4 else 0'))
    _qa(gym, capsys, '--answers', str(mine))
    _cli('settle', str(gym), 'two', '--as', 'open', *_WORD)
    with (gym / 'task.md').open('a') as task:
        task.write('It takes whole numbers only.\n')

    _qa(gym, capsys)

    (path,) = (tmp_path / 'reports').glob('*.questions.txt')
    _, right, two = path.read_text().split('\n## ')
    assert 'How it does it, by its author: It leaves out 4.\n' in right
    assert 'The cases that it failed, each with the reason, are beside this file, in ' in right
    assert path.with_name(path.name.replace('.questions.', '.cases.')).is_file()
    assert (
        'Ada settled it as open, but the task has changed since. The reason then: '
        'the task says nothing of it\n'
    ) in two and '.cases.txt' not in two


def test_every_line_of_an_output_is_there_and_so_is_a_line_end() -> None:
    def told(fix: str, answer: str) -> str:
        said = {OLD: fix, FIX: fix, ANSWER: answer}
        seen = {name: Printed(text=text, ended=True, steady=True) for name, text in said.items()}
        return questions('halves', [Question(title='x', path=gone, shown=Shown(printed=seen))])

    gone = Path('mine/x.diff')
    numbers = [str(number) for number in range(40)]
    others = [{'3': 'three', '37': 'x'}.get(number, number) for number in numbers]

    text = told('\n'.join(numbers), '\n'.join(others))
    ends = told('a,b\r\n1,2\r', 'a,b\n1,2')

    same = [f'      {number}\n' for number in numbers if number not in ('3', '37')]
    assert [line for line in same if line not in text] == []
    assert '    - 3\n    + three\n      4\n' in text and '    - 37\n    + x\n' in text
    assert '    - a,b\\r\n    - 1,2\\r\n    + a,b\n    + 1,2\n' in ends


def test_words_that_cannot_be_read_are_named(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mine = _folder(tmp_path / 'mine', ['two'], two=patch('2'))

    assert _cli('qa', str(gym), '--answers', str(mine)) == 2

    said = capsys.readouterr().err
    assert 'mine/answers.json does not hold what is wrong with each answer: ' in said
