"""A multi-turn gym takes answers only as controls, and the command line says how to give it one."""

import re
import shlex
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym.factory.scaffold import scaffold
from deepgym.qa.control_files import read_controls
from tests.build_records import a_build, a_report
from tests.test_factory import _cli
from tests.test_qa_artifact_checks import _SOUND, _TOTALS, _ledger, _write

pytestmark = pytest.mark.usefixtures('registry_cache')
_TOLD = re.compile(r'actions like (.+), wrong ones in (.+) and right ones in (.+), then run: (.+)')


@pytest.fixture
def said(capsys: pytest.CaptureFixture[str]) -> Callable[..., str]:
    """What the command says that refuses an answer, as one line."""

    def run(*args: str) -> str:
        capsys.readouterr()
        assert _cli(*args) == 2
        out, err = capsys.readouterr()
        return next(line.strip() for line in (out + err).splitlines() if 'ulti-turn' in line)

    return run


def test_run_and_qa_say_how_to_try_an_answer(
    said: Callable[..., str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    scaffold('ledger', 'multi-turn', tmp_path)
    (tmp_path / 'mine').mkdir()
    shutil.copy('ledger/reference_actions.json', 'mine/wrong.json')

    how = (
        'ledger is a multi-turn gym, which takes answers only as controls. To try your own, write '
        'each as a JSON list of actions like ledger/reference_actions.json, wrong ones in '
        'ledger/controls/must_fail/ and right ones in ledger/controls/must_pass/, then run: '
        'deepgym qa ./ledger --mode e2b'
    )
    assert said('run', './ledger', '--solution', 'mine/wrong.json', '--mode', 'e2b') == how
    assert said('qa', './ledger', '--answers', 'mine', '--mode', 'e2b') == f'Error: {how}'
    assert not (tmp_path / 'reports').exists()
    monkeypatch.chdir('ledger')
    assert said('run', '.', '--solution', 'x').startswith('ledger is a multi-turn gym')


def test_qa_reads_an_answer_from_where_it_was_told_to_go(
    said: Callable[..., str], tmp_path: Path
) -> None:
    """In the folder of the person, not in the link to it that holds the registered name."""
    gym = scaffold('ledger', 'multi-turn', tmp_path / 'my work')
    assert _cli('register', str(gym)) == 0

    told = _TOLD.search(said('run', 'local/ledger', '--solution', 'x', '--mode', 'local'))

    form, wrong, right, command = (shlex.split(part) for part in told.groups())
    for folder, name in ((wrong, 'mine.json'), (right, 'other.json')):
        Path(*folder).mkdir(exist_ok=True)
        shutil.copy(Path(*form), Path(*folder, name))
    controls, stray = read_controls(gym)
    assert {'must_fail/mine.json', 'must_pass/other.json'} < {c.label for c in controls}
    assert not stray and command == ['deepgym', 'qa', str(gym), '--mode', 'local']


@pytest.mark.parametrize(
    ('writes', 'built_in', 'given', 'mode'),
    [
        ('data', 'docker', [], 'docker'),
        ('data', 'docker', ['--mode', 'local'], 'local'),
        ('code', 'docker', [], 'e2b'),
        ('code', 'local', [], 'local'),
        ('code', None, [], 'auto'),
        ('code', None, ['--mode', 'docker'], 'e2b'),
        ('code', None, ['--mode', 'modal'], 'e2b'),
        ('code', None, ['--mode', 'apple'], 'e2b'),
        ('code', None, ['--mode', 'daytona'], 'daytona'),
    ],
)
def test_it_names_a_mode_that_can_grade_the_gym(
    writes: str,
    built_in: str | None,
    given: list[str],
    mode: str,
    said: Callable[..., str],
    tmp_path: Path,
) -> None:
    gym = scaffold('ledger', 'multi-turn', tmp_path)
    if writes == 'data':
        gym = _ledger(tmp_path, _SOUND, _write(_TOTALS))
    if built_in:
        a_build(a_report('pass'), gym_path=str(gym), mode=built_in)

    told = said('run', str(gym), '--solution', 'x', *given)

    assert told.endswith(f'then run: deepgym qa {gym} --mode {mode}')


@pytest.mark.parametrize('gym', ['file_manager', 'one without a reference'])
def test_no_answer_is_sent_into_deepgym_itself_or_to_where_qa_grades_none(
    gym: str, said: Callable[..., str], tmp_path: Path
) -> None:
    if gym != 'file_manager':
        gym = str(scaffold('ledger', 'multi-turn', tmp_path))
        Path(gym, 'reference_actions.json').unlink()

    told = said('run', gym, '--solution', 'x')

    assert told == 'Multi-turn environments need an agent: use dg.run_episode()'
