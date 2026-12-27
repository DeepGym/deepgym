"""What a repository keeps of an environment beside its folder: its history, and the same files in
other working folders."""

import os
import subprocess
from pathlib import Path

import pytest

from deepgym.factory.scaffold import scaffold
from deepgym.judge import JudgeJob
from deepgym.registry import load_environment_dir


def _git(folder: Path, *words: str) -> None:
    made_by = ['-c', 'user.name=a', '-c', 'user.email=a@b.c']
    subprocess.run(['git', '-C', str(folder), *made_by, *words], check=True)


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """A repository with an environment in it."""
    folder = tmp_path.resolve() / 'first'
    scaffold('gym', 'function', folder)
    for words in (['init', '-q'], ['add', '.'], ['commit', '-qm', 'x']):
        _git(folder, *words)
    return folder


@pytest.mark.parametrize('made_by', ['worktree', 'relative worktree', 'clone'])
def test_what_another_folder_keeps_of_it_is_hidden_too(repository: Path, made_by: str) -> None:
    """A second working folder of a repository, and a clone that takes its objects from there."""
    second = repository.with_name('second')
    if made_by == 'clone':
        _git(repository, 'clone', '-q', '--shared', str(repository), str(second))
    else:
        _git(repository, 'worktree', 'add', '-q', str(second))
    if made_by == 'relative worktree':  # as later versions of Git can write it
        named = repository / '.git/worktrees/second/gitdir'
        named.write_text(f'{os.path.relpath(second / ".git", named.parent)}\n')

    hidden = load_environment_dir(second / 'gym').own_folders

    assert [folder for folder in hidden if f'{repository}/.git/objects'.startswith(folder)]
    assert not {str(repository), str(second)}.intersection(hidden)
    if made_by != 'clone':  # Each has the gym itself once more.
        assert str(repository / 'gym') in hidden
        assert str(second / 'gym') in load_environment_dir(repository / 'gym').own_folders


@pytest.mark.skipif(os.geteuid() == 0, reason='root may enter every folder')
@pytest.mark.parametrize('closed', ['theirs', 'first/.git'])
def test_what_this_user_may_not_enter_ends_no_run(repository: Path, closed: str) -> None:
    """Such as the working folder of somebody else, in any mode. No answer enters it, either."""
    theirs = repository.with_name('theirs')
    theirs.mkdir()
    _git(repository, 'worktree', 'add', '-q', str(theirs / 'second'))
    folder = repository.parent / closed
    folder.chmod(0)
    try:
        job = JudgeJob.for_environment(load_environment_dir(repository / 'gym'), 'x = 1')
    finally:
        folder.chmod(0o755)
    assert job.own_folders[0] == str(repository / 'gym')
    assert not [path for path in job.own_folders if path.startswith(str(theirs))]


@pytest.mark.parametrize('said', [b'', bytes(40), b'gitdir: \xff\xfe/nowhere', b'something else'])
@pytest.mark.parametrize('file', ['second/.git', 'first/.git/worktrees/second/gitdir'])
def test_a_broken_repository_ends_no_run(repository: Path, file: str, said: bytes) -> None:
    """As a crash of the machine can leave one. It hides no folder around the environment."""
    second = repository.with_name('second')
    _git(repository, 'worktree', 'add', '-q', str(second))
    (repository.parent / file).write_bytes(said)

    for folder in (repository, second):
        hidden = load_environment_dir(folder / 'gym').own_folders
        assert hidden[0] == str(folder / 'gym')
        assert not {str(repository), str(second), str(repository.parent)}.intersection(hidden)


def test_what_is_gone_is_no_folder_to_hide(repository: Path) -> None:
    """A clone can name a repository that somebody has removed, and bwrap hides no folder that is
    not there: each run ended without a verdict."""
    clone = repository.with_name('clone')
    _git(repository, 'clone', '-q', '--shared', str(repository), str(clone))
    repository.rename(repository.with_name('moved'))

    hidden = load_environment_dir(clone / 'gym').own_folders

    assert hidden == (str(clone / 'gym'), str(clone / '.git'))
