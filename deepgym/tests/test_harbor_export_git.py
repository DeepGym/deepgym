"""An exported gym that calls git gets an image with it. Where a file of the repository only names a
git command, no build that worked before may end for that."""

import subprocess
import sys
from pathlib import Path

import pytest

from deepgym.cli import main
from deepgym.factory.scaffold import scaffold
from deepgym.harbor import export_environment
from deepgym.harbor.export_parts import NEEDS_GIT, TRIES_GIT, install_git
from deepgym.models import Environment
from deepgym.registry import load_environment, load_environment_dir
from tests.linear_time import assert_linear_time


def _git_step(env: Environment, folder: Path) -> str:
    """The step for git in the image of *env*, exported into *folder*, if there is one."""
    dockerfile = export_environment(env, folder) / 'environment' / 'Dockerfile'
    text = dockerfile.read_text()
    steps = [step for step in (NEEDS_GIT, TRIES_GIT) if text.endswith(step)]
    assert steps or 'git' not in text
    return ''.join(steps)


@pytest.mark.parametrize(
    ('verifier', 'calls'),
    [
        ('import shutil\nassert shutil.which("git", path="/usr/bin")', True),
        ("import subprocess\nsubprocess.run(['git', 'log'], check=True)", True),
        ("GIT = 'git'", True),
        ("GIT = '/usr/bin/git'", True),
        ("import os\nos.system(f'git -C {os.getcwd()} log')", True),
        ("import os\nos.system('cd repo && git log')", True),
        ("import os\nos.system('head=$(git rev-parse HEAD)')", True),
        ('SCRIPT = """set -e\n  git init -q\n"""', True),
        ("import os\nos.system('if ! git diff --quiet; then exit 1; fi')", True),
        ("import os\nos.system('GIT_PAGER=cat timeout 10 git log')", True),
        ("import os\nos.system('(git show HEAD)')", True),
        ("import os\nos.system('git version')", True),
        ("import os\nos.system('git count-objects -v')", True),
        ("import os\nos.system(f'cd {os.getcwd()} && git {os.name}')", True),
        ("import os\nos.system('set -e; git $ARGS')", True),
        ('"""Reads a git repository."""', False),
        ('"""Reads what is in a\n    git repository."""', False),
        ("HEAD = '.git/HEAD'", False),
        ("WORDS = ['digit', 'github', 'git-lfs', 'legit ']", False),
        ('# git log', False),
    ],
)
def test_the_image_has_git_however_the_verifier_calls_it(
    tmp_path: Path, verifier: str, calls: bool
) -> None:
    env = Environment(name='gym', task='t', verifier_code=f'{verifier}\nreturn 1.0')

    assert _git_step(env, tmp_path) == (NEEDS_GIT if calls else '')


@pytest.mark.parametrize(
    ('name', 'source', 'calls'),
    [
        ('commits.py', "import subprocess\n\nLOG = subprocess.run(['git', 'log'])\n", True),
        ('commits.sh', 'set -e\ngit log\n', True),
        ('commits.sh', 'set -e\ngit symbolic-ref HEAD\n', True),
        ('commits.json', '[{"command": "git log --oneline"}, {"command": "ls"}]\n', True),
        ('commits.json', '[{"script": "set -e\\ngit log\\n"}]\n', True),
        ('commits.yaml', '- argv: ["git", "log"]\n', True),
        ('commits.txt', 'Every commit of the git repository.\n', False),
    ],
)
def test_a_file_that_the_verifier_brings_along_counts_too(
    tmp_path: Path, name: str, source: str, calls: bool
) -> None:
    files = {name: source}
    env = Environment(name='gym', task='t', verifier_code='return 1.0', support_files=files)

    assert _git_step(env, tmp_path) == (NEEDS_GIT if calls else '')


def test_a_solution_that_calls_git_counts_where_the_verifier_does_not(tmp_path: Path) -> None:
    """Such a verifier reads what the answer left, and never says that git is missing."""
    gym = tmp_path / 'gym'
    gym.mkdir()
    (gym / 'verifier.py').write_text('return 1.0')
    (gym / 'reference_solution.py').write_text("import os\n\nos.system('git init')\n")

    env = Environment(name='gym', task='t', verifier_path=gym / 'verifier.py')

    assert _git_step(env, tmp_path / 'tasks') == NEEDS_GIT


@pytest.mark.parametrize(
    ('file', 'text', 'step'),
    [
        ('repo/README.md', '# x\n\n    git clone https://example.org/x.git\n', TRIES_GIT),
        ('repo/package.json', '{"repository": {"type": "git"}}\n', TRIES_GIT),
        ('repo/tools/release.py', "import os\n\nos.system('git tag v1')\n", TRIES_GIT),
        ('reference_solution.diff', '\n-Run git pull.\n+Run git pull first.\n', TRIES_GIT),
        ('variants.py', "\nGIT = 'git'\n", NEEDS_GIT),
    ],
)
def test_the_repository_only_asks_for_git_and_the_graders_files_need_it(
    tmp_path: Path, file: str, text: str, step: str
) -> None:
    gym = scaffold('gym', 'repo-patch', tmp_path)
    (gym / file).parent.mkdir(exist_ok=True)
    with (gym / file).open('a') as source:
        source.write(text)

    assert _git_step(load_environment_dir(gym), tmp_path / 'tasks') == step


@pytest.mark.parametrize('part', ['a;', '\n', ' ', 'a/', '"a/', 'git', 'git '])
def test_a_long_file_is_read_at_once(part: str) -> None:
    """Such as a minified script beside the verifier."""
    short, long = part * 2_500, part * 40_000

    assert_linear_time(lambda text: install_git({'page.js': text}), short, long)


@pytest.mark.parametrize(
    'source',
    ['TOTAL = ' + '1 + ' * 20_000 + '1', '(' * 1_000, 'a = "\0"', 'print "hello"'],
    ids=['too deep', 'too many brackets', 'a null byte', 'Python 2'],
)
def test_a_python_file_that_does_not_parse_is_read_as_text(source: str) -> None:
    """The repository that a gym is made from can hold one."""
    assert install_git({}, {'x.py': source}) == ''
    assert install_git({}, {'x.py': f'{source}\nos.system("git log")\n'}) == TRIES_GIT


def test_old_code_beside_the_verifier_warns_nobody(recwarn: pytest.WarningsRecorder) -> None:
    install_git({'old.py': "DIGITS = '\\d'\n"})

    assert not recwarn.list


def _built(step: str, folder: Path, programs: dict[str, str]) -> tuple[int, str, str]:
    """What *step* does in an image that has only *programs*, each given as a script."""
    for name, script in programs.items():
        (program := folder / name).write_text(f'#!/bin/sh\n{script}\n')
        program.chmod(0o755)
    command = ['/bin/sh', '-c', step.removeprefix('RUN ')]
    done = subprocess.run(command, env={'PATH': str(folder)}, capture_output=True, text=True)
    return done.returncode, done.stdout, done.stderr


@pytest.mark.parametrize('step', [NEEDS_GIT, TRIES_GIT], ids=['needs', 'tries'])
def test_a_step_installs_git_only_where_the_image_has_none(tmp_path: Path, step: str) -> None:
    apt = {'apt-get': 'echo "$@"', 'rm': ''}
    installed = 'update\ninstall -y --no-install-recommends git\n'

    assert _built(step, tmp_path, apt) == (0, installed, '')
    assert _built(step, tmp_path, {**apt, 'git': ''}) == (0, '', '')


@pytest.mark.parametrize('programs', [{}, {'apt-get': 'exit 100'}], ids=['no apt', 'apt fails'])
@pytest.mark.parametrize(
    ('step', 'code', 'says'),
    [
        (NEEDS_GIT, 1, 'This gym calls git, but the image has none and apt cannot install it. '),
        (TRIES_GIT, 0, 'A file of this gym seems to call git, but the image has none and apt '),
    ],
    ids=['needs', 'tries'],
)
def test_a_build_ends_only_where_the_gym_needs_git(
    tmp_path: Path, programs: dict[str, str], step: str, code: int, says: str
) -> None:
    ended, _, said = _built(step, tmp_path, programs)

    assert ended == code and said.splitlines()[-1].startswith(says)


def test_the_export_says_which_gyms_call_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The answers of cli_task do. The default image has no git, so none got a reward."""
    out = str(tmp_path / 'tasks')
    monkeypatch.setattr(
        sys, 'argv', ['deepgym', 'harbor', 'export', 'cli_task', 'two_sum', '--out', out]
    )

    main()

    said = (
        'cli_task calls git, so its image, python:3.12-slim, has to have git, or apt to install it'
    )
    assert capsys.readouterr().err == f'{said}\n'
    assert _git_step(load_environment('cli_task'), tmp_path) == NEEDS_GIT
    assert _git_step(load_environment('two_sum'), tmp_path) == ''
