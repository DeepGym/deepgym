"""``deepgym settle``: a person says what an answer is, if its author and the verifier disagree."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from deepgym.factory.approval import APPROVAL_FILE
from deepgym.qa.answer_files import Answer, Said
from deepgym.qa.control_files import read_controls
from deepgym.qa.settled import settle, word_on
from tests.test_factory import _cli
from tests.test_qa_answers import _FIVE, _REPAIRED, _ZERO, _answers
from tests.test_qa_answers import gym as gym_fixture  # noqa: F401

_WORD = ('--by', 'Ada', '--why', 'it knows\none sum only')


@pytest.fixture
def gym(gym_fixture: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:  # noqa: F811
    """A gym whose verifier pays ``mine/five.py``, which its author means as wrong."""
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    _cli('qa', str(gym_fixture), '--reruns', '0', '--answers', str(_mine(tmp_path)))
    return gym_fixture


def _mine(tmp_path: Path) -> Path:
    return _answers(tmp_path / 'mine', five=_FIVE, zero=_ZERO)


def _checks(gym: Path, capsys: pytest.CaptureFixture[str]) -> dict[str, tuple[str, str]]:
    capsys.readouterr()
    _cli('qa', str(gym), '--reruns', '0', '--json')
    (report,) = json.loads(capsys.readouterr().out)
    return {check['name']: (check['status'], check['details']) for check in report['checks']}


@pytest.mark.parametrize(
    ('word', 'kind', 'controls'),
    [('wrong', 'must_fail', 'fail'), ('right', 'must_pass', 'pass'), ('open', 'open', 'skip')],
)
def test_a_settled_answer_is_a_control_and_no_question_any_more(
    gym: Path, capsys: pytest.CaptureFixture[str], word: str, kind: str, controls: str
) -> None:
    assert _checks(gym, capsys)['answers'][0] == 'inconclusive'

    _cli('settle', str(gym), 'mine/five.py', '--as', word, '--by', 'Bob', '--why', 'at first')
    assert _cli('settle', str(gym), 'mine/five.py', '--as', word, *_WORD) == 0

    (control,) = (gym / 'controls').rglob('*.py')
    assert control.parent.name == kind and re.fullmatch(r'five-[0-9a-f]{8}\.py', control.name)
    line, _, text = control.read_text().partition('\n')
    assert re.fullmatch(
        r'# settled by Ada on \d{4}-\d\d-\d\d \(task [0-9a-f]{8}\): it knows one sum only', line
    )
    assert text == _FIVE
    assert str(control) in capsys.readouterr().out

    checks = _checks(gym, capsys)
    assert checks['answers'] == (
        'pass',
        f'1 settled: mine/five.py as {word}\n'
        '  1 meant as wrong, with less: mine/zero.py scored 0\n'
        '  This says nothing about new answers. After a repair, have some written.',
    )
    assert checks['controls'][0] == controls  # The verifier still pays it.
    if word == 'wrong':
        (gym / 'verifier.py').write_text(_REPAIRED)
        assert _checks(gym, capsys)['controls'][0] == 'pass'


def test_with_every_answer_settled_the_check_passes(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / 'mine/zero.py').unlink()
    _cli('qa', str(gym), '--reruns', '0', '--answers', str(tmp_path / 'mine'))
    _cli('settle', str(gym), 'five', '--as', 'open', *_WORD)

    status, details = _checks(gym, capsys)['answers']

    assert status == 'pass' and details.startswith('1 settled: mine/five.py as open\n')


def test_a_name_that_looks_like_a_digest_stands_for_nothing(gym: Path) -> None:
    """The author of an answer says who it is by. The digests are what the person had read."""
    five, by = _FIVE, 'X, input 11111111 (task 22222222): '
    answer = Answer(name='mine/five.py', path=gym, text=five, input='', said=Said(by=by))

    settle(gym, answer, 'The task.', 'open', 'Ada', 'x')

    controls = read_controls(gym)[0]
    assert 'written by X, input 11111111 (task 22222222):): x' in controls[0].settled
    assert word_on(five, 'The task.', controls).outdated == ''
    assert word_on(five, 'Another.', controls).outdated == 'the task has changed since'


def test_an_answer_whose_first_line_means_something_in_a_control_is_refused(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """It would be read as another answer, and asked again after every word on it."""
    hers = _answers(tmp_path / 'hers', six=f'# expect: 6\n{_FIVE}')
    _cli('qa', str(gym), '--reruns', '0', '--answers', str(hers))

    assert _cli('settle', str(gym), 'five', 'six', '--as', 'right', *_WORD) == 2

    assert 'hers/six.py begins with "# expect:"' in capsys.readouterr().err
    assert not (gym / 'controls').exists()  # Not the first one either.


def test_a_changed_task_asks_again_and_the_last_word_counts(
    gym: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _cli('settle', str(gym), 'five', '--as', 'open', *_WORD)
    with (gym / 'task.md').open('a') as task:
        task.write('It is right for any two whole numbers.\n')

    status, details = _checks(gym, capsys)['answers']

    assert status == 'inconclusive'
    assert details.startswith(
        '1 to settle, as the verifier does not see them as meant:\n'
        '    mine/five.py is meant as wrong and scored 1 (Ada settled it as open, but the task has '
        'changed since)\n'
    )

    _cli('settle', str(gym), 'five', '--as', 'wrong', *_WORD)

    assert [path.parent.name for path in (gym / 'controls').rglob('*.py')] == ['must_fail']
    assert 'mine/five.py as wrong' in _checks(gym, capsys)['answers'][1]


@pytest.mark.parametrize(
    ('word', 'kind', 'before'), [('open', 'open', 'skip'), ('right', 'must_pass', 'pass')]
)
def test_who_gets_the_gym_hears_that_a_word_is_out_of_date(
    gym: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    word: str,
    kind: str,
    before: str,
) -> None:
    """So does CI, which has none of the answers. The verifier still gives this one full marks."""
    _cli('settle', str(gym), 'five', '--as', word, *_WORD)
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports of another machine'))
    assert _checks(gym, capsys)['controls'][0] == before
    (gym / 'task.md').write_text('Write `add(a, b)`. It adds any two whole numbers.\n')
    (control,) = (gym / 'controls' / kind).iterdir()

    name = f'{kind}/{control.name}'
    stale = (
        f'{name}: the task has changed since Ada settled it as {word}. Settle it again: '
        f'deepgym settle ENV {name}'
    )
    assert _checks(gym, capsys)['controls'] == ('inconclusive', stale)
    (gym / 'controls/must_pass').mkdir(exist_ok=True)
    (gym / 'controls/must_pass/plain.py').write_text('def add(a, b):\n    return a + b\n')
    assert _checks(gym, capsys)['controls'] == ('inconclusive', stale)  # Others do not hide it.
    (gym / 'controls/must_pass/plain.py').unlink()

    # It is settled by its name there, as nobody has kept the answer on this machine.
    assert _cli('settle', str(gym), name, '--as', 'wrong', *_WORD) == 0
    assert [str(path.relative_to(gym)) for path in (gym / 'controls').rglob('*.py')] == [
        f'controls/must_fail/{control.name}'
    ]


@pytest.mark.parametrize(
    ('line', 'status'),
    [
        ('', 'inconclusive'),  # Whoever wrote the gym wrote this control too.
        ('# settled by Ada on 2026-12-27: it does what the task says\n', 'pass'),
    ],
)
def test_only_a_persons_word_settles_an_answer(
    gym: Path, capsys: pytest.CaptureFixture[str], line: str, status: str
) -> None:
    control = gym / 'controls/must_pass/five.py'
    control.parent.mkdir(parents=True)
    control.write_text(line + _FIVE)

    assert _checks(gym, capsys)['answers'][0] == status

    assert _cli('settle', str(gym), 'mine/five.py', '--as', 'wrong', *_WORD) == 0
    assert control.exists() == (not line)  # The last word takes the place of a word alone.


def test_qa_ends_with_the_command_and_settling_says_what_follows(
    gym: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    _cli('qa', str(gym), '--reruns', '0')
    said = f': deepgym settle {gym} mine/five.py --as wrong --by NAME --why TEXT'
    repair, command, then = capsys.readouterr().out.splitlines()[-3:]
    assert repair == 'If the verifier is mistaken, repair it and run QA again.'
    assert command.endswith(said)  # Nothing to cut off a copy.
    assert then.startswith('As wrong it becomes a control in controls/must_fail/, and QA fails if ')
    (gym / APPROVAL_FILE).write_text('{}')

    _cli('settle', str(gym), 'mine/five.py', '--as', 'open', *_WORD)

    assert f'{APPROVAL_FILE} does not fit the environment any more' in capsys.readouterr().out
    _cli('qa', str(gym), '--reruns', '0')
    assert 'deepgym settle' not in capsys.readouterr().out


def test_several_are_settled_at_once_and_the_last_line_names_the_repair(
    gym: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr('deepgym.cli_settle.shutil.which', lambda name: f'/bin/{name}')
    capsys.readouterr()

    assert _cli('settle', str(gym), 'five', 'six', '--as', 'wrong', *_WORD) == 2
    assert not (gym / 'controls').exists()  # With a slip in one name, none is settled.
    assert capsys.readouterr().err.endswith('. Nothing was settled\n')
    assert _cli('settle', str(gym), 'five', 'mine/zero.py', '--as', 'wrong', *_WORD) == 0

    said = capsys.readouterr().out
    assert said.count(' is settled as wrong: ') == len([*(gym / 'controls/must_fail').iterdir()])
    # QA comes first: they may have repaired it before they settled the answer.
    then = 'If that fails, add a test for the mistake that gets through, and run QA again.'
    assert f'\nNext: deepgym qa {gym}\n{then}\nOr let Claude' in said
    assert 'Its model provider gets the gym for this, with its verifier: ' in said
    assert said.endswith(f': deepgym build --repair {gym} --agent claude --headless\n')
    _cli('settle', str(gym), 'five', '--as', 'open', *_WORD)
    assert capsys.readouterr().out.endswith(f'\nNext: deepgym qa {gym}\n')  # Nobody is mistaken.


def test_the_command_for_an_answer_that_was_meant_as_right_says_so(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (gym / 'verifier.py').write_text("return {'score': 0.5, 'passed': False, 'details': ''}\n")
    (gym / 'reference_solution.py').write_text(_ZERO)
    capsys.readouterr()

    _cli('qa', str(gym), '--reruns', '0', '--answers', str(_answers(tmp_path / 'a', right_1=_FIVE)))

    *_, repair, clearer, command, _ = capsys.readouterr().out.splitlines()
    assert repair == 'If the verifier is mistaken, repair it and run QA again.'
    assert clearer == (
        'If the task can be read in two ways, make it clear there, as long as nobody has trained '
        'on the gym, and then settle the answer.'
    )
    assert command.endswith(f': deepgym settle {gym} a/right_1.py --as right --by NAME --why TEXT')


@pytest.mark.parametrize(
    ('answer', 'why', 'said'),
    [
        ('six', 'x', 'sums has no answer six. There are: hers/five.py, mine/five.py, mine/zero.py'),
        ('five.py', 'x', 'five.py can be hers/five.py or mine/five.py'),
        ('mine/five.py', ' ', '--by and --why need a name and a reason'),
    ],
)
def test_it_needs_a_reason_and_a_name_that_only_one_answer_has(
    gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], answer: str, why: str, said: str
) -> None:
    _cli('qa', str(gym), '--answers', str(_answers(tmp_path / 'hers', five=_ZERO)))
    capsys.readouterr()

    assert _cli('settle', str(gym), answer, '--as', 'open', '--by', 'Ada', '--why', why) == 2

    assert said in capsys.readouterr().err
    assert not (gym / 'controls').exists()


@pytest.mark.usefixtures('registry_cache')
def test_a_registered_gym_is_named_by_the_persons_own_folder(
    gym: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _cli('register', str(gym))

    assert _cli('settle', 'local/sums', 'five', '--as', 'open', *_WORD) == 0

    assert f'mine/five.py is settled as open: {gym}/controls/open/' in capsys.readouterr().out


def test_an_environment_of_deepgyms_own_is_left_as_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    mine = _answers(tmp_path / 'mine', five=_FIVE)
    _cli('qa', 'coin_change', '--reruns', '0', '--answers', str(mine))
    capsys.readouterr()

    assert _cli('settle', 'coin_change', 'five', '--as', 'wrong', *_WORD) == 2

    assert 'coin_change is a part of DeepGym. Copy its folder first: ' in capsys.readouterr().err


def test_an_earlier_word_stays_if_the_new_one_cannot_be_written(
    gym: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _cli('settle', str(gym), 'five', '--as', 'open', *_WORD)

    def full(*_: object, **__: object) -> None:
        raise OSError(28, 'No space left on device')

    monkeypatch.setattr('deepgym.qa.settled.write_atomically', full)

    assert _cli('settle', str(gym), 'five', '--as', 'wrong', *_WORD) != 0
    assert [path.parent.name for path in (gym / 'controls').rglob('*.py')] == ['open']


def test_the_agent_of_a_build_settles_nothing(
    gym: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv('DEEPGYM_BUILD_CHANNEL', 'preview')

    assert _cli('settle', str(gym), 'mine/five.py', '--as', 'open', *_WORD) == 2

    assert 'In a build (DEEPGYM_BUILD_CHANNEL is set)' in capsys.readouterr().err
    assert not (gym / 'controls').exists()
