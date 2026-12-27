"""``deepgym new --from COMMIT --files``: files of a Git repository in a new gym."""

import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

from deepgym.factory.builder import build
from deepgym.factory.check import static_checks
from tests.source_repo import FILES, OLD, commit, copied, git, new
from tests.test_builder_request import _agent_that


def test_files_are_copied_as_the_commit_has_them(
    fixed_project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        new(fixed_project, tmp_path, '--from', 'HEAD^', '--files', 'pay/plan.py', 'pay/', 'LICENSE')
        == 0
    )

    gym, said = tmp_path / 'due', capsys.readouterr().out
    assert copied(gym) == {name: data for name, data in FILES.items() if name != 'pay/logo.png'}
    assert f'from commit {git(fixed_project, "rev-parse", "HEAD^")[:12]}, byte for byte' in said
    assert 'Left out, as links, no text or in Git LFS: pay/link.py, pay/logo.png' in said
    # The verifier lists them all, and imports the one that was asked for first.
    names = ('pay/plan.py', 'pay/__init__.py', 'pay/words.txt', 'LICENSE')
    listed = ''.join(f'    {name!r},\n' for name in names)
    verifier = (gym / 'verifier.py').read_text()
    assert f'REPO_FILES = (\n{listed})\n' in verifier and "ENTRY = 'pay/plan.py'\n" in verifier
    assert not (gym / 'controls').exists(), 'they are for the code of the example'
    assert {check.status for check in static_checks(gym)} == {'pass'}


def test_a_dot_takes_the_whole_repository(fixed_project: Path, tmp_path: Path) -> None:
    assert new(fixed_project, tmp_path, '--from', 'HEAD^', '--files', '.') == 0
    wanted = {name: data for name, data in FILES.items() if name != 'pay/logo.png'}
    assert copied(tmp_path / 'due') == wanted
    # LICENSE is the first file, but the verifier imports a Python file.
    assert "ENTRY = 'pay/__init__.py'\n" in (tmp_path / 'due/verifier.py').read_text()


def test_names_and_modes_of_every_kind_are_copied(
    fixed_project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    files = {
        'odd/a b.py': b'A = 1\n',
        'odd/[a].py': b'B = 2\n',
        'odd/a.py': b'C = 3\n',
        'odd/\u0442\u0435\u0441\u0442.git/x.py': b'D = 4',  # Only a name of its own ends so.
        'odd/run': b'#!/bin/sh\nexit 0\n',
        'odd/big.csv': b'version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 9\n',
    }
    for name, data in files.items():
        (fixed_project / name).parent.mkdir(parents=True, exist_ok=True)
        (fixed_project / name).write_bytes(data)
    (fixed_project / 'odd/run').chmod(0o755)
    commit(fixed_project, {}, 'odd names')

    assert new(fixed_project, tmp_path, '--from', 'HEAD', '--files', 'odd') == 0
    assert new(fixed_project, tmp_path / 'one', '--from', 'HEAD', '--files', 'odd/[a].py') == 0

    lfs = 'odd/big.csv'
    assert copied(tmp_path / 'due') == {n: data for n, data in files.items() if n != lfs}
    assert copied(tmp_path / 'one/due') == {'odd/[a].py': files['odd/[a].py']}, 'it is no pattern'
    assert f'Git LFS: {lfs}\n' in capsys.readouterr().out


def test_a_name_that_is_no_text_is_left_out(
    fixed_project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blob = git(fixed_project, 'rev-parse', 'HEAD:LICENSE')
    rows = b'100644 blob %s\tf\xfcr.txt\n100644 blob %s\tok.txt\n' % ((blob.encode(),) * 2)
    tree = git(fixed_project, 'mktree', stdin=rows)
    made = git(fixed_project, 'commit-tree', tree, '-m', 'a name in Latin-1')

    assert new(fixed_project, tmp_path, '--from', made, '--files', '.') == 0

    assert copied(tmp_path / 'due') == {'ok.txt': FILES['LICENSE']}
    assert 'Git LFS: f\ufffdr.txt\n' in capsys.readouterr().out


@pytest.mark.parametrize(
    'pair',
    [('Readme.txt', 'readme.txt'), ('\u00fc.txt', 'u\u0308.txt'), ('Docs/a.md', 'docs/b.md')],
)
def test_two_names_that_a_disk_takes_for_one_are_refused(
    fixed_project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], pair: tuple[str, str]
) -> None:
    """On such a disk one would be written over the other, or into the other folder."""
    blob = git(fixed_project, 'rev-parse', 'HEAD:LICENSE')
    rows = ''
    for name in pair:  # A folder is a tree of its own.
        folder, _, file = name.rpartition('/')
        row = f'100644 blob {blob}\t{file}\n'
        inner = git(fixed_project, 'mktree', stdin=row.encode())
        rows += f'040000 tree {inner}\t{folder}\n' if folder else row
    tree = git(fixed_project, 'mktree', stdin=rows.encode())
    made = git(fixed_project, 'commit-tree', tree, '-m', 'a pair')

    assert new(fixed_project, tmp_path, '--from', made, '--files', '.') != 0

    assert 'many a disk takes them for one' in capsys.readouterr().err
    assert not (tmp_path / 'due').exists()


@pytest.mark.parametrize('link', ['repo', 'repo/pay', 'repo/pay/plan.py'])
def test_nothing_is_written_through_a_link_out_of_the_gym(
    fixed_project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], link: str
) -> None:
    gym, mine = tmp_path / 'due', tmp_path / 'mine'
    (mine / 'pay').mkdir(parents=True)
    (mine / 'pay/plan.py').write_text('my own work')
    (gym / link).parent.mkdir(parents=True)
    (gym / 'verifier.py').touch()
    (gym / link).symlink_to(mine / Path(link).relative_to('repo'))

    assert new(fixed_project, tmp_path, '--from', 'HEAD^', '--files', 'pay', 'LICENSE') != 0

    assert 'leads out of the gym through a link' in capsys.readouterr().err
    assert (mine / 'pay/plan.py').read_text() == 'my own work'
    assert not (mine / 'LICENSE').exists() and not (gym / 'repo/LICENSE').exists()


def test_a_gym_may_lie_below_a_linked_folder(fixed_project: Path, tmp_path: Path) -> None:
    """As below /tmp on a Mac: that link leads to the gym, and not out of it."""
    (tmp_path / 'gyms').mkdir()
    (tmp_path / 'linked').symlink_to('gyms')
    asked = ('--from', 'HEAD^', '--files', 'pay/plan.py')
    assert [new(fixed_project, tmp_path / 'linked', *asked) for _ in range(2)] == [0, 0]
    assert copied(tmp_path / 'gyms/due') == {'pay/plan.py': OLD}


def test_a_file_can_be_added_to_a_gym_that_is_there(
    fixed_project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert new(fixed_project, tmp_path, '--from', 'HEAD^', '--files', 'pay/plan.py') == 0
    (tmp_path / 'due/task.md').write_text('My words')
    (tmp_path / 'due/repo/pay/plan.py').write_text('def due(day): ...\n')
    capsys.readouterr()

    assert new(fixed_project, tmp_path, '--from', 'HEAD^', '--files', 'pay/__init__.py') == 0
    first = capsys.readouterr().out
    assert new(fixed_project, tmp_path, '--from', 'HEAD^', '--files', 'pay') == 0
    second = capsys.readouterr().out

    assert copied(tmp_path / 'due').keys() == {'pay/plan.py', 'pay/__init__.py', 'pay/words.txt'}
    assert copied(tmp_path / 'due')['pay/plan.py'] == OLD
    assert (tmp_path / 'due/task.md').read_text() == 'My words'
    for said in (first, second):
        assert 'due is there already, so only files under its repo/ were written.' in said
        assert 'List the ones that are new in REPO_FILES' in said
    # What the command writes over is named: it may have been the person's own work.
    assert 'Replaced' not in first
    assert 'Replaced, as another text was there: pay/plan.py\n' in second


@pytest.mark.parametrize(
    ('args', 'why'),
    [
        (
            ['--from', 'HEAD', '--files', 'pay/gone.py', 'pay/plan.py'],
            ': pay/gone.py. Paths start at the top of the repository\n',
        ),
        (['--from', 'v9', '--files', 'pay'], "'v9' names no commit of "),
        (['--from=--exec=x', '--files', 'pay'], "'--exec=x' names no commit of "),
        (['--from', 'HEAD', '--files', ''], 'has an empty path'),  # An unset variable, say.
        (['--files', 'pay'], 'go together'),
        (['--from', 'HEAD'], 'go together'),
        (['--from', 'HEAD', '--files', 'pay/logo.png'], 'none of these is one: pay/logo.png\n'),
        (['--from', 'HEAD', '--files', 'pay', '--kind', 'function'], 'needs --kind repo-patch'),
    ],
)
def test_nothing_is_written_when_the_files_cannot_be_had(
    fixed_project: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    args: list[str],
    why: str,
) -> None:
    assert new(fixed_project, tmp_path, *args) != 0

    assert why in capsys.readouterr().err
    assert not (tmp_path / 'due').exists()


@pytest.mark.parametrize('folder', ['..', '.git', '.GIT', '.git. ', '.g\u200cit', 'git~1'])
def test_a_path_that_git_does_not_check_out_is_refused(
    fixed_project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], folder: str
) -> None:
    """A commit made by hand can hold one, and it would lead out of the gym or into a ``.git``."""
    tree = git(fixed_project, 'rev-parse', 'HEAD:pay')
    for name in (folder, 'pay'):
        tree = git(fixed_project, 'mktree', stdin=f'040000 tree {tree}\t{name}\n'.encode())
    commit = git(fixed_project, 'commit-tree', tree, '-m', 'made by hand')

    assert new(fixed_project, tmp_path, '--from', commit, '--files', 'pay') != 0

    assert 'holds what git does not check out' in capsys.readouterr().err
    assert not (tmp_path / 'due').exists()


def test_a_repository_of_another_user_is_read_once_the_person_allows_it(
    fixed_project: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    own = tmp_path / 'bin' / 'git'
    own.parent.mkdir()
    # With git's own switch for its tests, every repository is another user's.
    switch = 'GIT_TEST_ASSUME_DIFFERENT_OWNER=1'
    own.write_text(f'#!/bin/sh\n{switch} exec {shutil.which("git")} "$@"\n')
    own.chmod(0o755)
    monkeypatch.setenv('PATH', f'{own.parent}{os.pathsep}{os.environ["PATH"]}')
    monkeypatch.setenv('GIT_CONFIG_NOSYSTEM', '1')
    monkeypatch.setenv('GIT_CONFIG_GLOBAL', str(tmp_path / 'config'))
    asked = ('--from', 'HEAD^', '--files', 'pay/plan.py')

    assert new(fixed_project, tmp_path, *asked) != 0
    said = capsys.readouterr().err
    subprocess.run(shlex.split(said.partition('If you trust it, run: ')[2]), check=True)

    assert 'another user owns it' in said and not (tmp_path / 'due').exists()
    assert new(fixed_project, tmp_path, *asked) == 0
    assert copied(tmp_path / 'due') == {'pay/plan.py': OLD}


@pytest.mark.usefixtures('bare_host')
def test_an_agent_copies_from_the_history_and_the_gate_compares(
    fixed_project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, builds_dir: Path
) -> None:
    """It names no repository: the build knows where the copy of the history lies."""
    command = 'deepgym new due --kind repo-patch --dir envs --from HEAD^ --files pay/plan.py'
    library = Path(__file__).resolve().parents[1] / 'src'
    before = git(fixed_project, 'rev-parse', 'HEAD^')
    _agent_that(
        f'sys.path.insert(0, {str(library)!r})\nfrom deepgym.cli import main\n'
        f'sys.argv = {command.split()}\nmain()\n'
        f'Path("SOURCE.md").write_text("Before the fix: {before}")',
        tmp_path,
        monkeypatch,
    )

    record = build(
        str(fixed_project),
        'claude',
        tmp_path / 'out',
        headless=True,
        mode='local',
        unsafe_local_qa=True,
    )

    assert record.report and copied(Path(record.gym_path or '')) == {'pay/plan.py': OLD}
    said = {check.name: check.details for check in record.report.checks}['source_files']
    assert said == f'1 of 1 files under repo/ are those of commit {before[:12]}, byte for byte'
