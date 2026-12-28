"""``deepgym check``, ``qa`` and ``run`` take the name of a set for every environment in it, as
``screen`` and ``harbor export`` do (see test_harbor_export_set.py)."""

import json
import shutil
from pathlib import Path

import pytest

from deepgym import cli_sets
from deepgym.core import DeepGym
from deepgym.qa.report import QACheck, QAReport
from deepgym.registry import load_environment
from tests.conftest import ENVS_DIR
from tests.harbor_grade_support import E2B, e2b_fixture, stub_registry  # noqa: F401
from tests.provider_outages import (  # noqa: F401
    DOWN,
    NO_REGISTRY,
    SAID,
    Provider,
    provider_fixture,
    reports_fixture,
)
from tests.test_factory import _cli
from tests.test_harbor_check import _rewards
from tests.test_harbor_task_config import task_folder
from tests.test_qa_mutants import needs_sandbox
from tests.test_registry_lookups import write_files

pytestmark = [needs_sandbox, pytest.mark.usefixtures('registry_cache')]

_GYMS = ('forsale/fizzbuzz', 'forsale/reverse_string', 'forsale/roman_to_integer')


@pytest.fixture
def forsale(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> Path:
    """The folder of three gyms, registered as the set forsale. The reference of the second is
    wrong."""
    folders = [
        shutil.copytree(ENVS_DIR / name.rpartition('/')[2], tmp_path / 'gyms' / name)
        for name in _GYMS
    ]
    wrong = 'def reverse_string(s):\n    return s\n'
    (folders[1] / 'reference_solution.py').write_text(wrong, encoding='utf-8')
    assert _cli('register', '--as', 'forsale', *map(str, folders)) == 0
    capsys.readouterr()
    return tmp_path / 'gyms'


def test_check_tells_the_broken_gym_of_a_set(
    forsale: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = forsale / _GYMS[0]
    answer = (first / 'reference_solution.py').read_text(encoding='utf-8')
    (first / 'task.md').write_text(answer, encoding='utf-8')  # it gives the answer away

    assert _cli('check', 'ForSale') == 1

    *rows, _, result, more = capsys.readouterr().out.splitlines()
    assert [row.split()[:3] for row in rows] == [
        ['ok', _GYMS[0], '10'],
        ['FAIL', _GYMS[1], 'reference_passes:'],
        ['ok', _GYMS[2], '10'],
    ]
    assert ' 10 checks passed; protocol: ' in rows[0]
    assert [row.endswith(' (warnings: 1)') for row in rows] == [True, False, False]
    assert result == 'result: FAIL'
    assert more == f'Every check and warning of one: deepgym check {_GYMS[1]} --mode local'


def test_a_gym_has_one_line_whatever_its_verifier_prints(
    forsale: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    crash = "raise RuntimeError('no cases')\n"
    (forsale / _GYMS[1] / 'verifier.py').write_text(crash, encoding='utf-8')

    assert _cli('check', 'forsale') == 1

    rows = capsys.readouterr().out.split('\n\n')[0].splitlines()
    assert [row.split()[1] for row in rows] == list(_GYMS)
    assert 'RuntimeError: no cases' in rows[1]


def test_check_prints_each_gym_of_a_set_once_it_is_checked(
    forsale: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    real = cli_sets.check_env

    def until_ctrl_c(folder: Path, dg: DeepGym) -> list:
        if folder.name == 'roman_to_integer':
            raise KeyboardInterrupt
        return real(folder, dg)

    monkeypatch.setattr(cli_sets, 'check_env', until_ctrl_c)

    assert _cli('check', 'forsale') == 130

    printed = capsys.readouterr().out.splitlines()
    assert [row.split()[0] for row in printed] == ['ok', 'FAIL']


@pytest.mark.parametrize(
    ('after', 'cells', 'code'),
    [(0, ['?'], 2), (6, ['ok', 'FAIL'], 1), (10, ['ok', 'FAIL', '?'], 1)],
)
def test_check_ends_with_the_provider_and_names_what_it_did_not_run(
    forsale: Path,
    provider: Provider,
    capsys: pytest.CaptureFixture[str],
    after: int,
    cells: list[str],
    code: int,
) -> None:
    provider.fails, provider.after = DOWN, after

    assert _cli('check', 'forsale') == code

    out = capsys.readouterr().out
    rows = out.split('\n\n')[0].splitlines()
    assert [row.split()[0] for row in rows] == cells
    assert all(SAID in row for row in rows if row.startswith('?'))
    assert rows[-1].endswith(' (and 4 more)') == (after == 10)  # its first run was judged
    assert provider.asked == 1
    unrun = _GYMS[len(cells) :]
    said = f'does not work: {", ".join(unrun)} ({len(unrun)})\n'
    assert (said in out) == bool(unrun) and ('Not run' in out) == bool(unrun)


def test_a_registry_that_does_not_answer_leaves_only_its_gym_undecided(
    forsale: Path, provider: Provider, capsys: pytest.CaptureFixture[str]
) -> None:
    provider.gyms[load_environment(_GYMS[0]).name] = [NO_REGISTRY] * 8  # each run, twice

    assert _cli('check', 'forsale') == 1

    rows = capsys.readouterr().out.splitlines()[:3]
    assert [row.split()[0] for row in rows] == ['?', 'FAIL', 'ok']


def test_a_gym_whose_folder_is_gone_is_undecided_alone(
    forsale: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shutil.rmtree(forsale / _GYMS[1])

    assert _cli('check', 'forsale') == 2

    rows = capsys.readouterr().out.splitlines()[:3]
    assert [row.split()[0] for row in rows] == ['ok', '?', 'ok']
    assert f"Environment '{_GYMS[1]}' not found" in rows[1]


def test_a_gym_that_check_can_not_run_leaves_the_set_undecided(
    registry_cache: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shutil.copytree(ENVS_DIR / 'fizzbuzz', registry_cache / 'mixed' / 'fizzbuzz')
    write_files(registry_cache / 'mixed' / 'repo_fix', ('task.md', 'test_patch.diff'))
    entries = [{'path': f'environments/mixed/{gym}'} for gym in ('fizzbuzz', 'repo_fix')]
    (registry_cache / 'mixed' / 'registry.json').write_text(json.dumps(entries), encoding='utf-8')

    assert _cli('check', 'mixed') == 2

    rows = capsys.readouterr().out.splitlines()[:2]
    assert [row.split()[0] for row in rows] == ['ok', '?']
    assert 'it runs only in its image' in rows[1]


def test_qa_reports_on_each_gym_of_a_set_and_on_none_twice(
    forsale: Path, reports: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _cli('qa', _GYMS[2], 'forsale', '--reruns', '0', '--json') == 1

    told = [(r['environment'], r['status']) for r in json.loads(capsys.readouterr().out)]
    assert told == [(_GYMS[2], 'pass'), (_GYMS[0], 'pass'), (_GYMS[1], 'fail')]
    saved = {path.name for path in reports.glob('*.json')}
    assert saved == {f'{name.replace("/", "_")}.json' for name in _GYMS}  # none of the set's name


@pytest.mark.parametrize(('names', 'code'), [(['mixed'], 2), (['mixed/quiz', 'mixed/desk'], 0)])
def test_a_gym_that_qa_skips_leaves_its_set_undecided(
    tmp_path: Path,
    reports: Path,
    capsys: pytest.CaptureFixture[str],
    names: list[str],
    code: int,
) -> None:
    """A skip alongside is fine for gyms named one by one, and for ``--all``."""
    shutil.copy(ENVS_DIR / 'computer_use' / '_checks.py', tmp_path)
    for gym, name in (('fizzbuzz', 'quiz'), ('computer_use/signup_form', 'desk')):
        shutil.copytree(ENVS_DIR / gym, tmp_path / name)
    assert _cli('register', '--as', 'mixed', str(tmp_path / 'quiz'), str(tmp_path / 'desk')) == 0
    capsys.readouterr()

    assert _cli('qa', *names, '--mode', 'local', '--reruns', '0', '--json') == code

    out, err = capsys.readouterr()
    told = [(r['environment'], r['status']) for r in json.loads(out)]
    assert told == [('mixed/quiz', 'pass'), ('mixed/desk', 'skip')]
    so = ', so the set is undecided' if code == 2 else ''
    assert f'Skipped{so}: mixed/desk, computer-use env needs ' in err


def test_qa_of_all_environments_does_not_explain_each_skip(
    reports: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """There can be many of them, and the table and the reports have each."""
    skip = QACheck(name='skipped', status='skip', details='it needs an agent')
    entries = [{'path': 'environments/one'}]
    monkeypatch.setattr('deepgym.registry.list_environments', lambda: entries)
    monkeypatch.setattr(
        'deepgym.qa.run_qa', lambda name, *args: QAReport(environment=name, checks=[skip])
    )
    assert _cli('qa', '--all') == 2
    out = capsys.readouterr().out
    assert '1 skipped' in out and 'it needs an agent' not in out


def test_qa_of_a_set_says_first_how_many_and_last_what_failed(
    forsale: Path, reports: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _cli('qa', 'forsale', '--reruns', '0') == 1

    out = capsys.readouterr().out
    assert out.startswith('Checking 3 environments. ')
    notes, end = out.split('\n\n')[-2:]
    assert notes.splitlines()[-1].startswith(f'{_GYMS[1]}: ')
    assert end.startswith('Environments: 2 passed, 1 failed, ')
    assert end.endswith(
        f'\nReports saved in {reports}\n'
        'Cases that each answer failed, and why: beside the reports, such as '
        'forsale_reverse_string.cases.txt (1 of 3 have one)\n'
    )


def test_run_scores_an_answer_on_no_gym_of_a_set_and_names_them(
    forsale: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    solution = str(ENVS_DIR / 'fizzbuzz' / 'reference_solution.py')

    assert _cli('run', 'forsale', '--solution', solution) == 2  # as whenever nothing was judged

    out, err = capsys.readouterr()
    assert out == ''  # No result, so none is shown.
    assert err.startswith('Error: forsale is a set of 3 environments')
    assert err.endswith(f'Name one of them: {", ".join(_GYMS)}\n')

    assert _cli('run', 'forsale', '--solution', solution, '--json') == 2
    assert json.loads(capsys.readouterr().out)['output'].startswith('forsale is a set of 3 ')


def test_an_error_names_the_first_gyms_of_a_large_set_and_how_to_see_all() -> None:
    said = cli_sets.name_one('mbpp', [f'mbpp/mbpp_{number}' for number in range(500)])

    assert said.startswith('mbpp is a set of 500 environments')
    assert said.endswith('mbpp/mbpp_19 and 480 more (deepgym list --examples names them all)')


def test_a_set_of_one_gym_is_that_gym(
    tmp_path: Path, reports: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gym = shutil.copytree(ENVS_DIR / 'fizzbuzz', tmp_path / 'fizzbuzz')
    assert _cli('register', '--as', 'solo', str(gym)) == 0

    assert _cli('check', 'solo') == 0
    assert 'reference_passes ' in capsys.readouterr().out  # every check of it
    assert _cli('qa', 'solo', '--reruns', '0') == 0
    assert _cli('run', 'solo', '--solution', str(gym / 'reference_solution.py')) == 0

    assert [path.name for path in reports.glob('*.json')] == ['solo_fizzbuzz.json']


@pytest.mark.parametrize('command', ['check fizzbuzz', 'qa fizzbuzz --reruns 0'])
def test_a_broken_gym_alone_in_a_set_is_not_taken_for_the_built_in_of_that_name(
    tmp_path: Path, reports: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    gym = shutil.copytree(ENVS_DIR / 'fizzbuzz', tmp_path / 'mine')
    wrong = 'def fizzbuzz(n, rules):\n    return []\n'
    (gym / 'reference_solution.py').write_text(wrong, encoding='utf-8')
    assert _cli('register', '--as', 'fizzbuzz', str(gym)) == 0

    assert _cli(*command.split()) == 1

    assert 'fizzbuzz/mine' in capsys.readouterr().out.partition('Registered')[2].partition('\n')[2]


@pytest.mark.parametrize('command', ['check', 'qa', 'run --solution x', 'harbor export --out o'])
def test_a_folder_of_a_sets_name_is_never_taken_for_the_set(
    forsale: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    monkeypatch.chdir(forsale)  # it holds the folder forsale

    assert _cli(*command.split(), 'forsale') != 0

    said = ''.join(capsys.readouterr())
    assert 'forsale is both a folder here and a registered environment' in said


def test_check_takes_a_gyms_folder_before_a_set_of_its_name(
    forsale: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """As it was before a name could be given: no script gets other gyms than its own."""
    shutil.copytree(ENVS_DIR / 'fizzbuzz', forsale / 'here' / 'forsale')
    monkeypatch.chdir(forsale / 'here')

    assert _cli('check', 'forsale') == 0

    assert 'reference_passes ' in capsys.readouterr().out  # every check of it


@pytest.mark.parametrize('works', [True, False])
def test_a_set_of_harbor_tasks_is_built_one_by_one_while_e2b_works(
    e2b: E2B,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    works: bool,
) -> None:
    _rewards(e2b, reference='1', empty='0')
    config = 'artifacts=["output"]\n[environment]\ndocker_image="python:stable"\n'
    for name in ('first', 'second'):
        task_folder(tmp_path / 'tasks' / name, config)  # without solution/solve.sh
    assert _cli('harbor', 'import', str(tmp_path / 'tasks'), '--register', 'harborset') == 0
    capsys.readouterr()
    logs, asked = tmp_path / 'logs', []

    def answer(dg: DeepGym, env: object) -> None:
        asked.append(env.name)
        if not works:
            raise DOWN

    monkeypatch.setattr('deepgym.qa.outage._PAUSE_S', 0)
    monkeypatch.setattr(DeepGym, 'try_provider', answer)

    assert _cli('check', 'harborset', '--mode', 'e2b', '--logs', str(logs)) == 2

    ran = ['first', 'second'] if works else ['first']
    out = capsys.readouterr().out
    assert sorted(path.name for path in (logs / 'harborset').iterdir()) == ran
    assert [f'?     harborset/{name}' in out for name in ('first', 'second')] == [True, works]
    assert ('does not work: harborset/second (1)' in out) != works
    assert set(asked) == set(ran)


def test_a_set_of_harbor_tasks_builds_nothing_unless_e2b_is_asked_for(
    e2b: E2B, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in ('first', 'second'):
        task_folder(tmp_path / 'tasks' / name, 'artifacts=["output"]\n')
    assert _cli('harbor', 'import', str(tmp_path / 'tasks'), '--register', 'harborset') == 0
    capsys.readouterr()

    assert _cli('check', 'harborset') == 0

    assert capsys.readouterr().out.count('nothing ran: --mode e2b builds and grades it') == 2
    assert e2b.boxes == []
