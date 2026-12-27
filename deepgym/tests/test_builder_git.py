"""The git commands a headless Claude build may run cannot start programs a repo config names."""

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym.factory.build_store import remove_left_folders
from deepgym.factory.builder_credentials import authoring_env
from deepgym.factory.builder_gate import reject_repository_data
from deepgym.factory.builder_git import (
    COMMANDS,
    DENIED,
    HISTORY,
    HISTORY_ENV,
    _own_safe_directories,
    allowed_git,
    git_prefix,
    git_prompt,
    repository,
    source_history,
)
from tests.test_builder_commands import _launch

pytestmark = pytest.mark.skipif(
    os.name != 'posix' or shutil.which('git') is None, reason='needs git and sh'
)
_SIGNATURE = (
    'gpgsig -----BEGIN PGP SIGNATURE-----\n \n iQEzBAABCAAdFiEE\n -----END PGP SIGNATURE-----\n'
)
_MISSING = '1' * 40  # A partial clone fetches a missing object through core.sshCommand.
_HOSTILE_KEYS = (
    'fsmonitor', 'textconv', 'external', 'filter', 'showsignature', 'pretty', 'submodule',
    'gpg', 'partialclone', 'promisor', 'sshcommand',
)  # fmt: skip


def _git(repo: Path, *args: str, stdin: str | None = None) -> str:
    done = subprocess.run(
        ['git', '-C', str(repo), '-c', 'user.name=t', '-c', 'user.email=t@t', *args],
        input=stdin,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def _hostile_repo(root: Path) -> Path:
    """A repo whose config, and its submodule's, run a marker from every hook log or show reads."""
    marker = shlex.quote(str(root / 'ran'))
    inner = root / 'inner'
    inner.mkdir()
    _git(inner, 'init', '-q')
    (inner / 'a.txt').write_text('1\n')
    _git(inner, 'add', '.')
    _git(inner, 'commit', '-qm', 'inner one')
    repo = root / 'source'
    repo.mkdir()
    _git(repo, 'init', '-q')
    (repo / '.gitattributes').write_text('*.txt diff=x filter=x\n')
    (repo / 'f.txt').write_text('a\n')
    _git(repo, '-c', 'protocol.file.allow=always', 'submodule', 'add', '-q', str(inner), 'sub')
    _git(repo, 'add', '.')
    _git(repo, 'commit', '-qm', 'one')
    (repo / 'f.txt').write_text('a\nb\n')
    (repo / 'sub' / 'a.txt').write_text('2\n')
    _git(repo / 'sub', 'commit', '-qam', 'inner two')
    _git(repo, 'add', '.')
    _git(repo, 'commit', '-qm', 'two')
    # A signed commit: verifying it runs the configured signing program.
    body = _git(repo, 'cat-file', 'commit', 'HEAD').replace('\n\n', f'\n{_SIGNATURE}\n', 1)
    signed = _git(repo, 'hash-object', '-t', 'commit', '-w', '--stdin', stdin=body)
    _git(repo, 'update-ref', 'HEAD', signed)
    signer = root / 'signer'  # Git runs gpg.*program directly, not through a shell.
    signer.write_text(f'#!/bin/sh\ntouch {marker}-gpg\n')
    signer.chmod(0o755)
    _git(repo / 'sub', 'config', 'diff.external', f'touch {marker}-submodule')
    for key, value in {
        'core.fsmonitor': f'touch {marker}-fsmonitor; false',
        'diff.x.textconv': f'sh -c \'touch {marker}-textconv; cat "$0"\'',
        'diff.external': f'touch {marker}-external',
        'diff.submodule': 'diff',
        'filter.x.clean': f'sh -c "touch {marker}-filter; cat"',
        'log.showSignature': 'true',
        'format.pretty': '%G?',
        **{f'gpg.{kind}program': str(signer) for kind in ('', 'openpgp.', 'ssh.', 'x509.')},
        'extensions.partialClone': 'origin',
        'remote.origin.url': 'ssh://example.invalid/x',
        'remote.origin.promisor': 'true',
        'core.sshCommand': f'touch {marker}-fetch; false',
    }.items():
        _git(repo, 'config', key, value)
    return repo


def _ran(root: Path) -> set[str]:
    """Names of the markers the repo's programs left, removing them."""
    ran = set()
    for path in root.glob('ran-*'):
        ran.add(path.name.removeprefix('ran-'))
        path.unlink()
    return ran


def _run_allowed(prefix: str, cwd: Path, env: dict[str, str], *extra: list[str]) -> None:
    """Run each allowed command, with log and show variants, from *cwd*."""
    log, show, ls_tree, rev_parse = ([*shlex.split(prefix), *c.split()] for c in COMMANDS)
    for argv in (
        log,
        [*log, '-p'],
        [*log, '--format=%G?'],
        [*log, '--pretty=%GG'],
        show,
        [*ls_tree, 'HEAD'],
        [*rev_parse, 'HEAD'],
        *([*base, *args] for base in (log, show) for args in extra),
    ):
        done = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True)
        assert done.returncode == 0, (argv, done.stderr)
    subprocess.run([*show, _MISSING], cwd=cwd, env=env, capture_output=True)


def test_local_history_is_a_fresh_copy_that_runs_nothing(tmp_path: Path) -> None:
    repo = _hostile_repo(tmp_path)
    for args in (['log'], ['log', '-p'], ['show', _MISSING]):
        subprocess.run(['git', *args], cwd=repo, capture_output=True)
    assert {'gpg', 'textconv', 'submodule', 'fetch'} <= _ran(tmp_path)  # Plain git runs them.
    workspace = tmp_path / 'workspace'  # The agent's shell starts here and cannot cd out.
    workspace.mkdir()
    (tmp_path / 'home').mkdir()
    env = authoring_env('claude', workspace, tmp_path / 'home', {}, sys.executable)
    build = tmp_path / 'build'
    build.mkdir()
    with source_history(repository(str(repo / 'f.txt')), build) as history:
        assert history is not None and sorted(p.name for p in history.iterdir()) == ['.git']
        config = (history / '.git' / 'config').read_text().lower()
        assert not [key for key in _HOSTILE_KEYS if key in config]
        assert not (history / '.git' / 'modules').exists()
        rules = allowed_git(history, remote=False)
        assert 'Bash(cd *)' not in rules and all(f'--git-dir={history}' in r for r in rules)
        _run_allowed(git_prefix(history), workspace, env, ['-p', '--submodule=diff'])
        _run_allowed(git_prefix(history), workspace, env, ['--submodule=log'])
    assert not _ran(tmp_path)
    assert not history.exists()


@pytest.mark.parametrize('linked', [False, True])
def test_a_repository_of_another_user_is_read_only_if_the_person_allows_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, linked: bool
) -> None:
    project, home, own = tmp_path / 'their "project"', tmp_path / 'home', tmp_path / 'bin' / 'git'
    for folder in (project, home, own.parent):
        folder.mkdir()
    # With git's own switch for its tests, what it clones is another user's.
    switch = '[ "$1" = clone ] && export GIT_TEST_ASSUME_DIFFERENT_OWNER=1'
    own.write_text(f'#!/bin/sh\n{switch}\nexec {shutil.which("git")} "$@"\n')
    own.chmod(0o755)
    for name in [name for name in os.environ if name.startswith('GIT_')]:
        monkeypatch.delenv(name)
    monkeypatch.setenv('GIT_CONFIG_NOSYSTEM', '1')
    monkeypatch.setenv('HOME', str(home))
    _git(project, 'init', '-q')
    _git(project, 'commit', '-q', '--allow-empty', '-m', 'one')
    _git(project, 'config', 'safe.directory', '*')  # A repository cannot vouch for itself.
    repo = tmp_path / 'tree' if linked else project
    if linked:
        _git(project, 'worktree', 'add', '-q', str(repo))
    monkeypatch.setenv('PATH', f'{own.parent}{os.pathsep}{os.environ["PATH"]}')
    monkeypatch.chdir(repo)
    plain = ['git', 'clone', '-q', '--no-local', '--', str(repo), str(home / 'plain')]
    # Git 2.54 does not look at the owner for such a clone.
    refuses = subprocess.run(plain, capture_output=True).returncode != 0
    hook = f'touch {shlex.quote(str(tmp_path / "ran"))}; exec "$@"'
    _git(repo, 'config', '--global', 'uploadpack.packObjectsHook', f"sh -c '{hook}' -")
    before = set(tmp_path.iterdir())

    if refuses:
        with pytest.raises(ValueError, match='another user owns it') as refused:
            with source_history(repo, tmp_path):
                pass
        _, _, advice = str(refused.value).partition('If you trust it, run: ')
        subprocess.run(shlex.split(advice), check=True)
    with source_history(repo, tmp_path) as history:
        assert _git(history, 'log', '--format=%s') == 'one'

    assert not _ran(tmp_path), 'no other setting of the person is taken over'
    assert set(tmp_path.iterdir()) == before


def test_an_empty_entry_takes_back_the_ones_before_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('GIT_CONFIG_NOSYSTEM', '1')
    monkeypatch.setenv('GIT_CONFIG_GLOBAL', str(tmp_path / 'config'))
    for entry in ('/w/one', '', '/w/two'):
        _git(tmp_path, 'config', '--global', '--add', 'safe.directory', entry)
    (tmp_path / 'handed on').write_bytes(_own_safe_directories())

    listed = _git(tmp_path, 'config', '--file', 'handed on', '--list').splitlines()

    entries = ['/w/one', '/w/one/.git', '', '/w/two', '/w/two/.git']
    assert listed == [f'safe.directory={entry}' for entry in entries]


def test_a_star_in_the_path_of_the_history_copy_matches_only_itself_in_a_rule(
    tmp_path: Path,
) -> None:
    """Claude Code 2.1.346 read a * in a Bash rule as any text, in quotes too, and \\* as a *.
    The prompt names the copy as it is."""
    history = tmp_path / 'h*x'
    assert all(f"'--git-dir={tmp_path}/h\\*x/.git'" in r for r in allowed_git(history, False))
    assert f"'--git-dir={history}/.git'" in git_prompt(history, remote=False)


def test_cli_git_does_not_find_a_repository_around_the_workspace(tmp_path: Path) -> None:
    """A workspace inside the source's repository: the CLIs' own git must not reach it."""
    workspace = _hostile_repo(tmp_path) / 'deepgym-build-x'
    workspace.mkdir()
    (tmp_path / 'home').mkdir()
    for agent in ('claude', 'codex'):
        env = authoring_env(agent, workspace, tmp_path / 'home', {}, sys.executable)
        for args in (['status'], ['log', '-p'], ['diff']):
            done = subprocess.run(['git', *args], cwd=workspace, env=env, capture_output=True)
            assert done.returncode != 0 and b'not a git repository' in done.stderr.lower()
    assert not _ran(tmp_path)


def test_pinned_settings_cover_a_clone_the_agent_makes(tmp_path: Path) -> None:
    """Defence in depth: the pins alone stop repo config read in place, from inside it."""
    repo = _hostile_repo(tmp_path)
    for folder in ('home', 'workspace'):  # The build makes the workspace's temporary folder.
        (tmp_path / folder).mkdir()
    env = authoring_env('claude', tmp_path / 'workspace', tmp_path / 'home', {}, sys.executable)
    _run_allowed(git_prefix(None), repo, env)
    assert not _ran(tmp_path)


def test_git_rejects_abbreviated_denied_options(tmp_path: Path) -> None:
    """A deny rule names each option in full; git must refuse every shorter spelling."""
    repo = tmp_path / 'repo'
    repo.mkdir()
    _git(repo, 'init', '-q')
    _git(repo, 'commit', '-q', '--allow-empty', '-m', 'one')
    for option in (denied for denied in DENIED if denied.startswith('--')):
        for end in range(len('--x'), len(option)):
            written = tmp_path / 'written'
            done = subprocess.run(
                ['git', 'log', '-1', f'{option[:end]}={written}'], cwd=repo, capture_output=True
            )
            assert done.returncode != 0 and not written.exists(), option[:end]


@pytest.mark.parametrize('agent', ['claude', 'codex'])
def test_the_copy_of_the_history_lies_in_the_builds_own_folder(
    agent: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bare_host: Path, builds_dir: Path
) -> None:
    """The commands of a Codex build read nothing in /tmp, where temporary files go on Linux."""
    source = tmp_path / 'source'
    source.mkdir()
    _git(source, 'init', '-q')
    (source / 'f.txt').write_text('a\n')
    _git(source, 'add', '.')
    _git(source, 'commit', '-qm', 'one')

    killed = builds_dir / ('a' * 32) / 'deepgym-history-x'
    killed.mkdir(parents=True)

    argv = _launch(agent, str(source), tmp_path, monkeypatch, headless=True)

    (record,) = builds_dir.glob('*.json')
    found = re.search(r'--git-dir=(\S+)/\.git', argv[-1])
    assert found is not None
    copy = Path(found[1])
    assert copy.parent.resolve() == record.with_suffix('').resolve()
    assert str(copy) in json.dumps(argv[:-1])  # What the sandbox lets a command read.
    # Codex hands its commands only the variables that it is told of.
    assert agent == 'claude' or HISTORY_ENV in json.dumps(argv)
    assert not copy.exists() and not killed.exists()


def test_a_build_removes_the_copy_that_a_killed_one_left(tmp_path: Path) -> None:
    """Not the copy of one that still runs, which holds its lock, nor what a link names."""
    import fcntl

    ended, running, linked = (tmp_path / 'builds' / (letter * 32) for letter in 'abc')
    elsewhere = tmp_path / 'elsewhere'
    for folder in (ended, running, elsewhere):
        (folder / 'deepgym-history-x' / '.git').mkdir(parents=True)
    linked.symlink_to(elsewhere)
    for folder in (ended, running, linked):
        folder.with_name(f'{folder.name}.lock').touch()

    with open(running.with_name(f'{running.name}.lock')) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        remove_left_folders(tmp_path / 'builds', f'{HISTORY}*')

    assert list(ended.iterdir()) == []
    assert (running / 'deepgym-history-x' / '.git').is_dir()
    assert (elsewhere / 'deepgym-history-x' / '.git').is_dir()


@pytest.mark.parametrize(
    'planted',
    [
        'envs/gym/data/.git/config',
        'envs/gym/nested/.GIT',
        'envs/gym/notes/link.txt',
        'envs/gym/store/HEAD',
        'envs/gym/store/head',
        'envs/gym/store/commondir',
        'envs/gym/store/Config.Worktree',
        'envs/HEAD',
        'envs/.git',
        '.git',
    ],
)
def test_gate_rejects_git_metadata_around_the_gym(tmp_path: Path, planted: str) -> None:
    gym = tmp_path / 'envs' / 'gym'
    (gym / 'data').mkdir(parents=True)
    (gym / 'task.md').write_text('Real task.\n')
    reject_repository_data(gym)  # A clean gym passes.
    path = tmp_path / planted
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('gitdir: /elsewhere\n' if path.suffix == '.txt' else 'ref: refs/heads/main\n')
    with pytest.raises(ValueError, match='looks like Git metadata') as error:
        reject_repository_data(gym)
    assert str(path.parent if path.name == 'config' else path) in str(error.value)


@pytest.mark.parametrize('name', ['.git', 'envs/.git'])
def test_an_empty_git_folder_beside_the_gym_is_no_repository(tmp_path: Path, name: str) -> None:
    """On Linux Codex puts one into the workspace while a command runs, `deepgym qa` too. One
    with a file in it, one that nobody may list and a link are refused, and so is an empty one
    in the gym."""
    gym = tmp_path / 'envs' / 'gym'
    gym.mkdir(parents=True)
    beside = tmp_path / name
    beside.mkdir()
    reject_repository_data(gym)

    (beside / 'config').touch()
    for mode in (0o700, 0):
        beside.chmod(mode)
        with pytest.raises(ValueError, match='looks like Git metadata'):
            reject_repository_data(gym)
    beside.chmod(0o700)
    (beside / 'config').unlink()
    beside.rmdir()
    (tmp_path / 'elsewhere').mkdir()
    beside.symlink_to(tmp_path / 'elsewhere')
    with pytest.raises(ValueError, match='looks like Git metadata'):
        reject_repository_data(gym)
    beside.unlink()
    (gym / '.git').mkdir()
    with pytest.raises(ValueError, match='looks like Git metadata'):
        reject_repository_data(gym)


def test_gate_rejects_a_split_git_directory_that_git_status_runs(tmp_path: Path) -> None:
    """The reviewer's repro: HEAD and commondir here; objects, refs and config in meta/."""
    gym = tmp_path / 'envs' / 'gym'
    meta = gym / 'meta'
    (meta / 'objects').mkdir(parents=True)
    (meta / 'refs' / 'heads').mkdir(parents=True)
    marker = shlex.quote(str(tmp_path / 'ran-fsmonitor'))
    (meta / 'config').write_text(
        '[core]\n\trepositoryformatversion = 1\n'
        f'\tfsmonitor = touch {marker}; false\n[extensions]\n\tworktreeConfig = true\n'
    )
    planted = gym / 'cache'
    planted.mkdir()
    (planted / 'HEAD').write_text('ref: refs/heads/main\n')
    (planted / 'commondir').write_text('../meta\n')
    (planted / 'config.worktree').write_text(f'[core]\n\tworktree = {gym}\n')
    subprocess.run(['git', 'status'], cwd=planted, capture_output=True)
    assert _ran(tmp_path) == {'fsmonitor'}  # The layout is live: plain git status runs it.
    with pytest.raises(ValueError, match='looks like Git metadata') as error:
        reject_repository_data(gym)
    for name in ('HEAD', 'commondir', 'config.worktree'):
        assert str(planted / name) in str(error.value)
