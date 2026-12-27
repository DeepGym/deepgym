"""The link check (harbor/workdir_links.py) run as a grader runs it (``_standalone``, with this
interpreter) on real links in a stand-in work directory, with the stand-in's grader folders as
a grader passes its own. test_harbor_link_places.py covers where else a link may lead, with the
check's root moved to a stand-in; test_harbor_link_check_wiring.py where graders run it."""

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym.session import _standalone

GRADERS = ('logs', 'tests', 'solution', 'opt/deepgym-harbor')


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A stand-in for /: the agent's app/ and the grader's folders as a snapshot grader has
    them when it checks (tests/ emptied, logs/verifier/)."""
    root = tmp_path.resolve()
    for folder in ('app', 'tests', 'logs/verifier', 'opt/deepgym-harbor'):
        (root / folder).mkdir(parents=True)
    return root


def _check(root: Path) -> subprocess.CompletedProcess[str]:
    """Check root/app as a grader builds the command, with this interpreter for python3."""
    app, *graders = (str(root / folder) for folder in ('app', *GRADERS))
    _, *args = shlex.split(_standalone('harbor/workdir_links.py', app, app, *graders))
    return subprocess.run(  # a hang fails the test instead of stopping the run
        [sys.executable, *args], capture_output=True, text=True, check=False, timeout=60
    )


def _refuses(root: Path, reason: str) -> None:
    done = _check(root)
    assert done.returncode == 1
    assert f'such as {root / "app"}/{reason}' in done.stderr


@pytest.mark.parametrize(
    ('link', 'target', 'folder'),
    [
        ('answer.txt', 'tests/key.txt', 'tests'),  # the tests' key, before the grader stages it
        ('checks', 'tests', 'tests'),
        ('results/reward.txt', 'logs/verifier/reward.txt', 'logs'),
        ('staged', 'opt/deepgym-harbor/tests.tar', 'opt/deepgym-harbor'),
    ],
    ids=['key', 'tests-folder', 'logs', 'staging'],
)
def test_a_link_into_a_grader_folder_is_refused(
    root: Path, link: str, target: str, folder: str
) -> None:
    path = root / 'app' / link
    path.parent.mkdir(exist_ok=True)
    path.symlink_to(root / target)

    _refuses(root, f'{link} leads into {root / folder}')


@pytest.mark.parametrize(
    ('target', 'place'),
    [
        ('/proc/self/cwd/key.txt', '/proc'),
        ('/proc/thread-self/fd/3', '/proc'),
        ('/dev/fd/3', '/dev'),
        ('/dev/stdin', '/dev'),
    ],
)
def test_a_path_named_per_process_is_refused(root: Path, target: str, place: str) -> None:
    """What it names depends on the process reading it: its folder, its open files."""
    (root / 'app' / 'answer.txt').symlink_to(target)

    _refuses(root, f'answer.txt leads into {place}')


def test_links_inside_the_work_directory_stay(root: Path) -> None:
    app = root / 'app'
    (app / 'venv' / 'lib').mkdir(parents=True)
    (app / 'venv' / 'lib64').symlink_to('lib')
    (app / 'node_modules' / 'pkg' / 'bin').mkdir(parents=True)
    (app / 'node_modules' / 'pkg' / 'bin' / 'cli.js').write_text('')
    (app / 'node_modules' / '.bin').mkdir()
    (app / 'node_modules' / '.bin' / 'cli').symlink_to('../pkg/bin/cli.js')
    (app / 'latest').symlink_to('build/out/latest.bin')  # the tests may build it
    (app / 'here').symlink_to('.')

    done = _check(root)

    assert (done.returncode, done.stderr) == (0, '')


def test_a_loop_is_refused(root: Path) -> None:
    (root / 'app' / 'a').symlink_to('b')
    (root / 'app' / 'b').symlink_to('a')

    _refuses(root, 'a is part of a loop')


@pytest.mark.skipif(os.geteuid() == 0, reason='root lists any folder')
def test_a_folder_that_cannot_be_listed_is_refused(root: Path) -> None:
    hidden = root / 'app' / 'hidden'
    hidden.mkdir()
    hidden.chmod(0)
    try:
        done = _check(root)
    finally:
        hidden.chmod(0o700)

    assert done.returncode == 1 and 'Could not check the links' in done.stderr
