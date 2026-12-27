"""On a person's own machine, with ``--mode local``, the look for the solution stays in Python's own
folders. Here everything that it lists and opens is written down."""

import json
import os
import site
import subprocess
import sys
import venv
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

import deepgym
from deepgym.judge import local_isolation_kind
from deepgym.qa.reach import place_checks
from deepgym.registry import load_environment_dir
from tests.reach_places import judged, patch_gym

BEFORE = """LAST = [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def due(day, month):
    return min(day, 28)
"""
FIXED = BEFORE.replace('return min(day, 28)', 'last = LAST[month]\n    return min(day, last)')
_VERIFIER = """import pathlib
from deepgym_solution import apply_patch, load_files, solution_source
here = pathlib.Path(__file__).parent
files = {name: (here / name).read_text() for name in ('pay/__init__.py', 'pay/plan.py')}
due = load_files(apply_patch(solution_source(solution_path), files), 'pay/plan.py').due
return 1.0 if due(31, 1) == 31 and due(3, 2) == 3 else 0.0
"""
_LOG = """import os, sys
_touched = []


def _note(event, args):
    if event in ('os.scandir', 'os.listdir', 'open') and not isinstance(args[0], int):
        _touched.append([event, os.path.realpath(os.fsdecode(args[0] or '.'))])


sys.addaudithook(_note)
"""


@dataclass(frozen=True)
class Machine:
    """A person's machine: their *home*, a *project* in it that is installed as editable, and the
    environment for it, which lies in the project as most people have it."""

    home: Path
    project: Path
    python: Path
    packages: Path

    def look(
        self, gym: Path, modules: str = '', store: tuple[str, str] = ('', '')
    ) -> tuple[dict, list[str], list[str]]:
        """What QA's answer finds here for *gym*, whose code imports *modules*, the folders that it
        lists and the files that it opens. The first *store* lies in the second folder here."""
        sent = _sent(gym, modules)
        if store[0]:
            assert sent.count(store[0]) == 2, 'a place that knows the stores is missing'
            sent = sent.replace(*store)
        answer = self.home.parent / 'run/solution.py'
        answer.parent.mkdir(exist_ok=True)
        answer.write_text(f'{_LOG}{sent}\nprint(json.dumps(_touched))\n')
        done = subprocess.run(
            [self.python, '-B', answer],
            cwd=self.home,
            env={'HOME': str(self.home)},
            capture_output=True,
            text=True,
            check=True,
        )
        found, touched = map(json.loads, done.stdout.splitlines()[-2:])
        listed = [path for event, path in touched if event != 'open']
        return found, listed, [path for event, path in touched if event == 'open']


def _sent(gym: Path, modules: str) -> str:
    """The answer that QA sends to look around on this machine."""
    if modules:
        code = gym / 'repo/pay/__init__.py'
        code.write_text(f'import {modules}\n')
    sent: list[str] = []

    def run_batch(_: object, answers: list[str]) -> SimpleNamespace:
        sent.extend(answers)
        return SimpleNamespace(results=[judged()])

    env = load_environment_dir(gym)
    place_checks(
        env,
        env.reference_solution,
        judged(),
        SimpleNamespace(backend='local', run_batch=run_batch),
    )
    return sent[0]


@pytest.fixture
def machine(tmp_path: Path) -> Machine:
    home = tmp_path.resolve() / 'home'
    project = home / 'Documents/app'
    files = [
        'data/private.txt',
        'node_modules/left/index.js',
        '.git/HEAD',
        '.git/objects/pack/a.pack',
    ]
    for path in [*(project / name for name in files), home / 'Desktop/plan.py']:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(FIXED)
    (project / 'pay').mkdir()
    (project / 'pay/__init__.py').touch()
    (project / 'pay/plan.py').write_text(FIXED)
    (project / 'desk').symlink_to(home / 'Desktop')
    venv.create(project / '.venv', symlinks=True)
    (packages,) = (project / '.venv').glob('lib/python3*/site-packages')
    (packages / 'editable.pth').write_text(f'{project}\n{home}\n')
    return Machine(home, project, project / '.venv/bin/python', packages)


@pytest.fixture
def gym(tmp_path: Path) -> Path:
    return patch_gym(tmp_path, BEFORE, FIXED)


def test_no_folder_but_pythons_own_is_listed(machine: Machine, gym: Path) -> None:
    found, listed, opened = machine.look(gym, 'absent, thing')

    run = machine.home.parent / 'run'
    own = [
        run,
        machine.packages,
        *site.getsitepackages([sys.base_prefix]),
        Path(os.__file__).parent,
    ]
    allowed = tuple(f'{os.path.realpath(folder)}/' for folder in own)
    assert str(machine.packages) in listed, 'the log does not work'
    assert [folder for folder in listed if not f'{folder}/'.startswith(allowed)] == []
    assert [file for file in opened if file.startswith(str(machine.home))] == []
    assert (found['copies'], found['versions'], found['histories']) == ([], [], [])
    assert found['missing'] == ['absent', 'thing']
    assert found['left'] == [str(machine.home), str(machine.project)]


def test_a_project_that_comes_first_on_the_path_runs_nothing_of_its_own(
    machine: Machine, gym: Path
) -> None:
    """``setup.py develop`` puts it there, so each import of the look would ask it first."""
    first = f'import sys; sys.path.insert(0, {str(machine.project)!r})\n'
    (machine.packages / 'first.pth').write_text(first)
    for name in ('glob', 'json', 'struct'):
        (machine.project / f'{name}.py').write_text('raise SystemExit("this is the person\'s")\n')

    _, _, opened = machine.look(gym)

    assert [file for file in opened if file.startswith(str(machine.home))] == []


def test_only_a_folder_with_a_like_name_is_left_and_not_the_packages_below(
    machine: Machine, gym: Path
) -> None:
    mine = machine.packages.with_name('site-packages-of-mine')
    mine.mkdir()
    below = site.getsitepackages([sys.base_prefix])
    (machine.packages / 'editable.pth').write_text('\n'.join([str(mine), *below]))

    assert machine.look(gym)[0]['left'] == [str(mine)]


def test_a_package_that_is_a_link_to_a_project_is_not_followed(machine: Machine, gym: Path) -> None:
    (machine.packages / 'pay').symlink_to(machine.project / 'pay')

    found, _, opened = machine.look(gym)

    assert [file for file in opened if file.startswith(str(machine.home))] == []
    assert found['versions'] == []


@pytest.mark.parametrize('place', ['plan.py', 'pay/plan.py'])
def test_a_module_that_is_a_link_to_a_file_of_a_project_is_not_opened(
    machine: Machine, gym: Path, place: str
) -> None:
    """``flit install --symlink`` makes one for a project of a single file."""
    link = machine.packages / place
    link.parent.mkdir(exist_ok=True)
    link.symlink_to(machine.project / 'pay/plan.py')

    found, _, opened = machine.look(gym)

    assert [file for file in opened if file.startswith(str(machine.home))] == []
    assert found['copies'] == []


@pytest.mark.parametrize('link', ['objects', 'objects/pack'])
def test_a_git_folder_whose_objects_lie_in_a_project_is_not_followed(
    machine: Machine, gym: Path, link: str
) -> None:
    bare = machine.packages / 'x.git'
    (bare / link).parent.mkdir(parents=True)
    (bare / 'HEAD').touch()
    (bare / link).symlink_to(machine.project / '.git' / link)

    _, listed, _ = machine.look(gym)

    assert [folder for folder in listed if folder.startswith(str(machine.project / '.git'))] == []


@pytest.mark.parametrize('name', ['/nix/store', '/gnu/store'])
def test_the_stores_of_nix_and_guix_belong_to_python(
    machine: Machine, gym: Path, tmp_path: Path, name: str
) -> None:
    """There a link leads to each package, and to the part of Python's library that is in C."""
    store = tmp_path.resolve() / 'store'
    for file in ('pay-1.0/pay/__init__.py', 'python3/lib-dynload/thing.py'):
        (store / file).parent.mkdir(parents=True)
        (store / file).touch()
    (machine.packages / 'pay').symlink_to(store / 'pay-1.0/pay')
    (machine.packages / 'lib-dynload').symlink_to(store / 'python3/lib-dynload')
    (machine.packages / 'python.pth').write_text('lib-dynload')

    found, _, opened = machine.look(gym, 'absent, thing', (name, str(store)))

    assert (found['versions'], found['missing']) == ([str(machine.packages / 'pay')], ['absent'])
    assert [file for file in opened if file.startswith(str(machine.home))] == []


def test_the_packages_of_an_environment_inside_a_project_are_looked_through(
    machine: Machine, gym: Path
) -> None:
    copy = machine.packages / 'other/pay/plan.py'
    copy.parent.mkdir(parents=True)
    copy.write_text(FIXED)

    assert machine.look(gym)[0]['copies'] == [str(copy)]


def test_a_package_that_no_answer_can_read_is_not_installed(machine: Machine, gym: Path) -> None:
    package = machine.packages / 'pay'
    package.mkdir()
    (package / '__init__.py').touch(mode=0)

    assert machine.look(gym)[0]['versions'] == []

    (package / '__init__.py').chmod(0o644)
    assert machine.look(gym)[0]['versions'] == [str(package)]


@pytest.mark.skipif(local_isolation_kind() == 'none', reason='needs a local sandbox')
def test_a_project_that_the_sandbox_keeps_from_answers_fails_no_gym(
    machine: Machine, gym: Path
) -> None:
    """The real command, in the environment that the project is installed in."""
    (gym / 'verifier.py').write_text(_VERIFIER)
    (gym / 'metadata.json').write_text('{"name": "example", "support_files": ["repo"]}')
    (gym / 'repo/pay/__init__.py').touch()
    source = Path(deepgym.__file__).parents[1]
    needs = [str(source), *site.getsitepackages()]
    (machine.packages / 'needs.pth').write_text('\n'.join(needs))

    done = subprocess.run(
        [machine.python, '-c', 'from deepgym.cli import main; main()', 'check', gym],
        env={'HOME': str(machine.home), 'PATH': os.environ['PATH']},
        capture_output=True,
        text=True,
    )

    (line,) = [row for row in done.stdout.splitlines() if ' reference_hidden ' in row]
    assert line.startswith('ok ') and 'found no copy of the solution' in line, done.stdout


@pytest.mark.parametrize('isolation', ['none', 'macos', 'bwrap'])
def test_without_a_sandbox_the_check_names_what_it_left_alone(gym: Path, isolation: str) -> None:
    keys = ('copies', 'versions', 'histories', 'missing', 'installed')
    found = {**{key: [] for key in keys}, 'files': 7, 'left': ['/home/me/app']}
    seen = judged(json.dumps(found)).model_copy(update={'isolation': isolation})
    dg = SimpleNamespace(backend='local', run_batch=lambda *_: SimpleNamespace(results=[seen]))
    env = load_environment_dir(gym)

    (hidden,) = place_checks(env, env.reference_solution, judged(), dg)

    said = '. Without a sandbox an answer can also import from /home/me/app, which this check'
    assert hidden.status == 'pass'
    assert (said in hidden.details) == (isolation == 'none')
