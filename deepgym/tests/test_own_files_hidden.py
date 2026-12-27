"""In local mode no answer reads the files of its own environment, wherever they lie."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym import judge, local_reads, solution_runtime
from deepgym.core import DeepGym
from deepgym.exceptions import SandboxError
from deepgym.factory.scaffold import scaffold
from deepgym.judge import JudgeJob
from deepgym.models import Environment
from deepgym.qa.reach import place_checks
from deepgym.registry import load_environment_dir
from tests import test_local_reads
from tests.test_factory import _cli
from tests.test_local_reads import needs_sandbox, read_by

project = test_local_reads.project  # The same fixture, bound here so pytest finds it by name.


@pytest.fixture
def among_packages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A folder that an answer sees, as it does site-packages, by a name that needs care."""
    folder = tmp_path.resolve() / 'Übung "für" alle \\ 練習 \a'
    folder.mkdir()
    real = local_reads.python_trees
    monkeypatch.setattr(judge, 'python_trees', lambda shown: [*real(shown), str(folder)])
    return folder


@needs_sandbox
@pytest.mark.parametrize('kept', ['.git', '.hg', '.svn', '.jj'])
def test_an_answer_reads_nothing_of_its_own_environment(
    among_packages: Path, tmp_path: Path, local_dg: DeepGym, kept: str
) -> None:
    """Nor of the history around it, which has the same files."""
    gym = scaffold('gym', 'function', among_packages / 'gyms/envs')
    history = among_packages / f'gyms/{kept}/objects/ab/cdef'
    history.parent.mkdir(parents=True)
    for file in (history, among_packages / 'beside.py'):
        file.write_text('here = True\n')
    files = [gym / 'verifier.py', gym / 'reference_solution.py', history]
    files.append(among_packages / 'beside.py')
    (tmp_path / 'link').symlink_to(gym)
    by_a_link = Environment(task='t', verifier_path=tmp_path / 'link/verifier.py')

    for env in (load_environment_dir(gym), load_environment_dir(tmp_path / 'link'), by_a_link):
        assert read_by(env, files, local_dg) == ['beside.py']


@needs_sandbox
def test_a_file_that_is_a_link_is_hidden_where_it_lies(
    among_packages: Path, tmp_path: Path, local_dg: DeepGym
) -> None:
    """And so is the folder that the link is in, by whatever path it was given."""
    names = ('verifier.py', 'reference_solution.py')
    shared = [among_packages / f'shared {name}' / name for name in names]
    beside = among_packages / 'gym/notes.txt'
    for file in (*shared, beside):
        file.parent.mkdir()
        file.write_text('return 1.0')
    for file in shared:
        (beside.parent / file.name).symlink_to(file)
    (tmp_path / 'link').symlink_to(beside.parent)

    env = Environment(task='t', verifier_path=tmp_path / 'link/verifier.py')

    assert read_by(env, [*shared, beside], local_dg) == []


@needs_sandbox
def test_the_environments_beside_it_are_hidden_too(
    among_packages: Path, tmp_path: Path, local_dg: DeepGym
) -> None:
    """A later one can have the fix in its code. A package with a verifier.py is none, and no answer
    comes to one that lies elsewhere, behind a link."""
    first, second = (scaffold(name, 'function', among_packages) for name in ('first', 'second'))
    for name in ('package', 'another'):
        (among_packages / name).mkdir()
        (among_packages / name / 'verifier.py').touch()
    (among_packages / 'link').symlink_to(scaffold('third', 'function', tmp_path / 'elsewhere'))

    files = [folder / 'reference_solution.py' for folder in (second, among_packages / 'link')]
    files.append(among_packages / 'package/verifier.py')

    assert read_by(load_environment_dir(first), files, local_dg) == ['verifier.py']


@needs_sandbox
def test_many_environments_are_hidden_with_the_folder_around_them(
    among_packages: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each by itself, thousands of them took seconds for each start, or were too many arguments."""
    monkeypatch.setattr(local_reads, '_MANY', 1)
    first, *others = (scaffold(n, 'function', among_packages / 'envs') for n in ('a', 'b', 'c'))
    files = [among_packages / 'envs/list.py', *(o / 'reference_solution.py' for o in others)]
    files[0].touch()

    assert read_by(load_environment_dir(first), files, local_dg) == []
    monkeypatch.syspath_prepend(among_packages / 'envs')  # Now it holds what Python imports from.
    monkeypatch.syspath_prepend('/')
    assert read_by(load_environment_dir(first), files, local_dg) == ['list.py']


@needs_sandbox
@pytest.mark.parametrize('many', [1, 100])
def test_a_set_inside_a_set_is_hidden_as_well(
    among_packages: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, many: int
) -> None:
    """What is hidden for others, or for the history around them, never shows an environment to its
    own answers."""
    monkeypatch.setattr(local_reads, '_MANY', many)
    top = [scaffold(name, 'function', among_packages) for name in ('a', 'b', 'c')]
    below = [scaffold(name, 'function', among_packages / 'sets') for name in ('d', 'e', 'f')]
    (among_packages / '.git').mkdir()

    for own in (top[0], below[0]):
        env = load_environment_dir(own)
        assert read_by(env, [own / 'reference_solution.py', own / 'verifier.py'], local_dg) == []
        assert judge.local_isolation([], env.own_folders)['hide'][-1] == str(own)


@needs_sandbox
@pytest.mark.parametrize('command', ['run', 'run-batch'])
def test_a_verifier_that_is_given_as_a_file_hides_what_lies_beside_it(
    among_packages: Path, tmp_path: Path, command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    gym = among_packages / 'gym'
    answers = tmp_path / 'answers'
    for folder in (gym, answers):
        folder.mkdir()
    (gym / 'verifier.py').write_text(
        'from deepgym_solution import load_solution\n\n\n'
        'def verify(solution_path):\n    return float(load_solution(solution_path).f() == 1)\n'
    )
    right = 'def f():\n    return 1\n'
    (gym / 'reference_solution.py').write_text(right)
    opens = f'exec(open({str(gym / "reference_solution.py")!r}).read())\n'
    answer = answers / 'answer.py'
    given = ('--solution', answer) if command == 'run' else ('--solutions-dir', answers)

    passed = []
    for text in (right, opens):
        answer.write_text(text)
        words = (command, '--task', 't', '--verifier', gym / 'verifier.py', *given)
        _cli(*map(str, words), '--mode', 'local')
        passed.append(re.search(r'Result: +PASS|Passed: +1', capsys.readouterr().out) is not None)

    assert passed == [True, False]


@needs_sandbox
def test_qa_finds_no_solution_where_an_answer_finds_none(project: Path, local_dg: DeepGym) -> None:
    (packages,) = project.glob('lib/python3*/site-packages')
    gym = scaffold('gym', 'function', packages / 'gyms')
    env, reference = load_environment_dir(gym), (gym / 'reference_solution.py').read_text()

    checks = place_checks(env, reference, local_dg.run(env, reference), local_dg)

    (hidden,) = [check for check in checks if check.name == 'reference_hidden']
    assert hidden.passed, hidden.details


@pytest.mark.skipif(judge.local_isolation_kind() != 'bwrap', reason='only Linux has capabilities')
@pytest.mark.parametrize('root', [False, True], ids=['a user', 'root'])
def test_an_answer_holds_no_capabilities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, root: bool
) -> None:
    """Also if DeepGym runs as root. With them it could change what the sandbox shows."""
    monkeypatch.setenv('DEEPGYM_ISOLATION', json.dumps(judge.local_isolation([])))
    look = 'print(*[line.split()[1] for line in open("/proc/self/status") if line[:3] == "Cap"])'
    answer = [judge.sandbox_python(), '-I', '-c', look]
    command = solution_runtime._launch_argv(answer, str(tmp_path))
    if root and os.getuid():
        become = ['unshare', '--user', '--map-root-user']
        if subprocess.run([*become, 'true']).returncode:
            pytest.skip('nobody becomes root here')
        command = become + command

    done = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)

    assert done.stdout, done.stderr
    assert {int(held, 16) for held in done.stdout.split()} == {0}


@pytest.mark.skipif(judge.local_isolation_kind() != 'bwrap', reason='macOS tells it by a call')
@pytest.mark.parametrize('starts', ['load_solution(solution_path)', 'run_solution(solution_path)'])
def test_an_answer_reads_no_variable_of_its_judge(local_dg: DeepGym, starts: str) -> None:
    """Such as a password that the verifier needs."""
    verifier = (
        'from deepgym_solution import load_solution, run_solution\n\n'
        f'def verify(solution_path):\n    answer = {starts}\n'
        "    return {'score': 0.5, 'details': getattr(answer, 'stdout', None) or answer.said}\n"
    )
    answer = (
        'import glob\nsaid = ""\n'
        'for path in glob.glob("/proc/[0-9]*/environ"):\n    said += open(path).read()\n'
        'print(said)\n'
    )
    env = Environment(task='t', verifier_code=verifier, env_vars={'PASSWORD': 'CANARY'})

    said = local_dg.run(env, answer).output

    assert 'PATH=' in said and 'CANARY' not in said


@needs_sandbox
def test_an_environment_around_what_an_answer_needs_is_not_graded(
    project: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Such as a verifier that lies right among Python's packages, or in a folder of programs."""
    (packages,) = project.glob('lib/python3*/site-packages')
    monkeypatch.setattr(sys, 'path', [*sys.path, str(packages)])

    for folder in (packages, project / 'bin'):
        (folder / 'verifier.py').write_text('return 1.0')
        env = Environment(task='t', verifier_path=folder / 'verifier.py')
        with pytest.raises(SandboxError) as refused:
            local_dg.run(env, 'x = 1')
        assert str(refused.value).startswith(f'The folder of this environment, {folder}, holds')
        assert str(refused.value).endswith('Give the environment a folder of its own.')


@pytest.mark.skipif(os.geteuid() == 0, reason='root may list every folder')
def test_a_folder_that_may_not_be_listed_ends_no_run(tmp_path: Path) -> None:
    gym = scaffold('gym', 'function', tmp_path.resolve() / 'envs')
    gym.parent.chmod(0o300)
    try:
        hidden = local_reads.out_of_sight([str(gym)], [str(tmp_path.resolve())])
    finally:
        gym.parent.chmod(0o755)
    assert hidden == [str(gym)]


def test_the_folder_where_deepgym_is_started_is_not_needed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`python -m deepgym` puts it first on Python's path."""
    gym = str(tmp_path.resolve() / 'gym')
    (tmp_path / 'gym').mkdir()
    monkeypatch.setattr(sys, 'path', [gym, *sys.path])

    assert local_reads.out_of_sight([gym], [str(tmp_path.resolve())]) == [gym]


def test_a_folder_is_hidden_by_each_path_that_leads_to_it(tmp_path: Path) -> None:
    """A store that lies elsewhere, behind a link, and a folder that nobody shows."""
    root = tmp_path.resolve()
    (root / 'data/store/gym').mkdir(parents=True)
    (root / 'nix').symlink_to('data')
    (root / 'bin').symlink_to('data/store')
    gym = str(root / 'data/store/gym')

    assert local_reads.out_of_sight([gym], [f'{root}/nix/store']) == [f'{root}/nix/store/gym']
    assert local_reads.out_of_sight([gym], [f'{root}/bin']) == [gym]
    assert local_reads.out_of_sight([gym], ['/usr/lib']) == []


@pytest.mark.skipif(sys.platform != 'darwin', reason='only macOS takes both names for the same')
def test_a_folder_is_hidden_in_whatever_letters_it_is_named(tmp_path: Path) -> None:
    root = str(tmp_path.resolve())
    hidden = local_reads.out_of_sight([f'{root}/Share/gym'], [f'{root}/share'])
    assert hidden == [f'{root}/share/gym']


def test_the_folders_are_kept_by_a_copy_and_are_no_part_of_the_fingerprint(tmp_path: Path) -> None:
    env = load_environment_dir(scaffold('gym', 'function', tmp_path))
    here = (os.path.realpath(tmp_path / 'gym'),)

    assert env.own_folders == env.with_verifier('return 1.0').own_folders == here
    assert JudgeJob.for_environment(env.with_verifier('return 1.0'), '').own_folders == here
    assert 'folders' not in env.with_verifier('return 1.0').model_dump_json()
    assert Environment(task='t', verifier_code='return 1.0').own_folders == ()
