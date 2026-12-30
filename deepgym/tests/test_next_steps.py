"""What ``deepgym qa ENV`` says last: what a person can do now."""

from __future__ import annotations

import shutil
from argparse import Namespace
from pathlib import Path

import pytest

from deepgym.cli_next_steps import next_steps
from deepgym.factory.scaffold import scaffold
from deepgym.qa.report import ANSWERS_CHECK, CONTROLS_CHECK, QACheck, QAReport
from tests.test_factory import _cli
from tests.test_harbor_task_config import task_folder
from tests.test_qa_harbor_report import _ran

_NO_SHORTCUT = QACheck(
    name=CONTROLS_CHECK, status='inconclusive', details='none ran', no_shortcut_control=True
)
_AS_MEANT = QACheck(name=ANSWERS_CHECK, status='pass', details='1 settled')
_SOLVED = QACheck(name='reference_passes', status='pass', details='')
_KNOWN = 'This pass means that the answers known so far score as they should.'
_OF_A_PATCH = (
    f'{_KNOWN}\nClaude Code can write new ones in ten minutes to an hour. Its model provider '
    'gets the task, the files under repo/ and the fix: deepgym qa GYM --mode docker --second-ai '
    'claude'
)
_OF_HARBOR = (
    f'{_KNOWN}\nClaude Code can write new ones in ten minutes to two hours. Its model provider '
    "gets the instruction, the solution and what it reads on the agents' machine: deepgym qa GYM "
    '--mode e2b --second-ai claude'
)
_BY_HAND = f'{_KNOWN}\nTo try new ones of somebody who has only the task: deepgym qa GYM'


@pytest.fixture
def gym(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    """A folder of the kind that the test names."""
    if request.param != 'harbor':
        return scaffold('cents', request.param, tmp_path)
    task = task_folder(tmp_path / 'cents', '[environment]\ndocker_image = "fixture"\n')
    (task / 'solution').mkdir()
    (task / 'solution/solve.sh').write_text('echo 4 > sum.txt\n')
    return task


def _steps(
    gym: Path,
    *checks: QACheck,
    mode: str = 'docker',
    answers: str | None = None,
    second_ai: str | None = None,
) -> str:
    report = QAReport(environment='cents', checks=list(checks))
    args = Namespace(mode=mode, answers=answers, second_ai=second_ai)
    return '\n'.join(next_steps(report, gym, args)).replace(str(gym), 'GYM')


@pytest.mark.parametrize(
    ('gym', 'claude', 'then'),
    [
        ('harbor', True, _OF_HARBOR),
        ('harbor', False, f'{_BY_HAND} --mode e2b --answers FOLDER'),
        ('repo-patch', True, _OF_A_PATCH),
        ('repo-patch', False, f'{_BY_HAND} --mode docker --answers FOLDER'),
        ('function', True, f'{_BY_HAND} --mode docker --answers FOLDER'),
    ],
    indirect=['gym'],
)
def test_a_pass_with_answers_says_how_to_get_new_ones(
    gym: Path, claude: bool, then: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, 'which', lambda _: '/bin/claude' if claude else None)
    by_hand = then.startswith(_BY_HAND)

    assert _steps(gym, _AS_MEANT) == then
    assert _steps(gym, _AS_MEANT, answers='mine') == (_KNOWN if by_hand else then)
    assert not _steps(gym, _AS_MEANT, second_ai='claude')  # These are new.
    assert not _steps(gym, _SOLVED)
    assert not _steps(gym, _AS_MEANT, _SOLVED.model_copy(update={'status': 'fail'}))
    if 'docker' in then:  # QA runs locally without the option.
        assert _steps(gym, _AS_MEANT, mode='local') == then.replace(' --mode docker', '')


@pytest.mark.parametrize(
    ('gym', 'one', 'more'),
    [
        (
            'harbor',
            'a script',
            ', and your tests can tell its 0 from that of the untouched task. How ',
        ),
        ('function', 'an answer', '.'),
    ],
    indirect=['gym'],
)
def test_without_a_shortcut_of_the_author_it_says_what_to_add(
    gym: Path, one: str, more: str
) -> None:
    said = f'QA stays INCONCLUSIVE until {one} in controls/must_zero/ shows that a shortcut earns '
    steps = _steps(gym, _SOLVED, _NO_SHORTCUT, _AS_MEANT)
    assert steps.startswith(f'{said}nothing{more}') and steps.count('\n') == 0
    # Without a reference that passes, something else has to be put right first.
    assert not _steps(gym, _NO_SHORTCUT)
    for status in ('fail', 'inconclusive'):
        assert not _steps(gym, _SOLVED.model_copy(update={'status': status}), _NO_SHORTCUT)
    broken = QACheck(name='empty_fails', status='fail', details='')
    assert not _steps(gym, _SOLVED, _NO_SHORTCUT, broken)
    if one == 'a script':
        link = steps.rpartition(' ')[2]
        page, _, section = link.partition('#')
        text = Path(__file__).parents[1] / 'docs/environments' / Path(page).name
        assert section.replace('-', ' ') in text.read_text().lower()

    # What to settle comes first, as it can change the tests.
    waits = QACheck(
        name=ANSWERS_CHECK, status='inconclusive', details='', graded={'a/w.sh': _ran(1, None)}
    )
    first, *_, settled, last = _steps(gym, _SOLVED, _NO_SHORTCUT, waits).splitlines()
    assert first.startswith('If the verifier is mistaken') and last == steps
    assert settled.endswith('As open, QA names it and does not grade it.')


def test_with_several_gyms_each_line_says_whose_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def run_qa(gym: Path, *_: object) -> QAReport:
        return QAReport(environment=gym.name, checks=[_SOLVED, _NO_SHORTCUT])

    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    monkeypatch.setattr('deepgym.qa.run_qa', run_qa)
    gyms = [str(scaffold(name, 'function', tmp_path)) for name in ('cents', 'sums')]

    for named, whose in ((gyms, ['cents: ', 'sums: ']), (gyms[:1], [''])):
        assert _cli('qa', *named) == 2
        said = capsys.readouterr().out.splitlines()
        steps = [line.partition('QA stays INCONCLUSIVE') for line in said]
        assert [before for before, found, _ in steps if found] == whose


@pytest.mark.parametrize('gym', ['function', 'repo-patch', 'harbor'], indirect=True)
def test_a_gym_that_is_edited_while_qa_runs_is_no_error(
    gym: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def run_qa(*_: object) -> QAReport:
        about = gym / ('task.toml' if (gym / 'task.toml').exists() else 'metadata.json')
        about.write_text(about.read_text()[:20])
        return QAReport(environment='cents', checks=[_SOLVED, _AS_MEANT])

    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    monkeypatch.setattr('deepgym.qa.run_qa', run_qa)

    assert _cli('qa', str(gym)) == 0
    assert capsys.readouterr().out.splitlines()[-1] == _KNOWN
    assert not _steps(gym, _SOLVED, _NO_SHORTCUT)
