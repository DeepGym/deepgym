"""Keep a build agent's commands off the home folder's own entries and the links beside them.

On macOS, the real CLIs' sandboxes deny each listed path. On Linux the Codex profile for each
is checked here only.
"""

import os
import sys
from pathlib import Path

import pytest

from deepgym.factory import builder_reads
from deepgym.factory.builder_reads import unreadable_paths
from deepgym.factory.builder_sandbox import sandbox_args
from tests import test_builder
from tests.test_builder_reads import _REMOTE, _denied, _unreadable

pytestmark = test_builder.pytestmark  # The host's home is the test's folder.


def _plant(home: Path) -> list[Path]:
    """Made-up files and folders in *home*, as a home folder holds them."""
    for folder in ('Desktop', 'Documents/notes', 'other-project'):
        (home / folder).mkdir(parents=True)
    for path in ('.env', 'Desktop/x', 'Documents/notes/x', 'other-project/main.py'):
        (home / path).write_text('not a real secret\n')
    return [home / name for name in ('.env', 'Desktop', 'Documents', 'other-project')]


def test_a_workspace_in_the_home_folder_denies_its_other_entries(tmp_path: Path) -> None:
    """`deepgym build` from the home folder makes its workspace there."""
    entries = _plant(tmp_path)
    workspace = tmp_path / 'deepgym-build-x'
    workspace.mkdir()
    (tmp_path / 'b' / 'home').mkdir(parents=True)  # The build's folder.

    unreadable = _unreadable(workspace, tmp_path)

    assert {path.resolve() for path in entries} <= set(unreadable)
    for path in (workspace, tmp_path, tmp_path / 'b'):
        assert path.resolve() not in unreadable


def test_a_workspace_outside_the_home_folder_denies_the_home_folder_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / 'home'
    entries = _plant(home)
    monkeypatch.setenv('HOME', str(home))
    workspace = tmp_path / 'elsewhere' / 'ws'
    workspace.mkdir(parents=True)

    unreadable = _unreadable(workspace, tmp_path)

    assert {path.resolve() for path in entries} <= set(unreadable)
    assert home.resolve() not in unreadable


def test_a_home_folder_that_does_not_exist_still_denies_its_logins_and_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As for a service user whose HOME names no folder: there are no entries to list."""
    home = tmp_path / 'missing'
    monkeypatch.setenv('HOME', str(home))
    workspace = tmp_path / 'ws'
    workspace.mkdir()

    assert home.resolve() / '.ssh' in _unreadable(workspace, tmp_path)


def test_a_home_folder_at_the_filesystem_root_leaves_the_system_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As in a container that runs as a user with no home of its own."""
    monkeypatch.setenv('HOME', '/')

    unreadable = _unreadable(Path('/deepgym-build-x'), tmp_path)

    assert Path('/.ssh') in unreadable
    assert not {Path(name).resolve() for name in ('/etc', '/usr', '/tmp', '/dev')} & set(unreadable)


def test_a_folder_named_like_the_home_folder_is_not_in_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """~/../home2 starts with the home folder's name but is beside it, not in it."""
    home = tmp_path / 'home'
    (home / 'notes').mkdir(parents=True)
    workspace = tmp_path / 'home2' / 'ws'
    workspace.mkdir(parents=True)
    (tmp_path / 'home2' / 'other').mkdir()
    monkeypatch.setenv('HOME', str(home))

    unreadable = _unreadable(workspace, tmp_path)

    assert (home / 'notes').resolve() in unreadable
    assert (tmp_path / 'home2' / 'other').resolve() not in unreadable


def test_a_login_reached_through_a_link_below_the_home_folder_is_denied_where_it_leads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read through ~/.config/gh or CODEX_HOME reaches where the link leads."""
    home, vault = tmp_path / 'home', tmp_path / 'vault'
    (home / '.config').mkdir(parents=True)
    (vault / 'gh').mkdir(parents=True)
    (vault / 'codex').mkdir()
    (home / '.config/gh').symlink_to(vault / 'gh')
    (tmp_path / 'codex-link').symlink_to(vault / 'codex')
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('CODEX_HOME', str(tmp_path / 'codex-link'))
    workspace = tmp_path / 'elsewhere/ws'
    workspace.mkdir(parents=True)

    unreadable = _unreadable(workspace, tmp_path)

    assert {(vault / 'gh').resolve(), (vault / 'codex').resolve()} <= set(unreadable)


def test_a_home_link_to_tmp_leaves_tmp_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude Code's commands keep their temp files in /tmp/claude-<uid>."""
    if tmp_path.resolve().is_relative_to(Path('/tmp').resolve()):
        pytest.skip('pytest keeps its temp folders in /tmp here, as on Linux')
    home = tmp_path / 'home'
    home.mkdir()
    (home / 'tmp').symlink_to('/tmp')
    monkeypatch.setenv('HOME', str(home))
    workspace = tmp_path / 'elsewhere/ws'
    workspace.mkdir(parents=True)

    unreadable = _unreadable(workspace, tmp_path)

    assert Path('/tmp').resolve() not in unreadable


def test_a_home_link_to_another_users_folder_leaves_it_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """/etc holds the certificates commands need; a link to the user's own files is denied."""
    home, mine = tmp_path / 'home', tmp_path / 'mine'
    home.mkdir()
    mine.mkdir()
    (home / 'etc').symlink_to('/etc')
    (home / 'mine').symlink_to(mine)
    monkeypatch.setenv('HOME', str(home))
    workspace = tmp_path / 'elsewhere' / 'ws'
    workspace.mkdir(parents=True)

    unreadable = _unreadable(workspace, tmp_path)

    assert Path('/etc').resolve() not in unreadable
    assert mine.resolve() in unreadable


def test_a_home_link_to_another_users_files_in_the_home_folder_is_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a link that leads out of the home folder is left alone for another user's files."""
    home = tmp_path / 'home'
    (home / 'tools' / 'bin').mkdir(parents=True)
    (home / 'tools' / 'notes').mkdir()
    (home / 'notes-link').symlink_to(home / 'tools' / 'notes')
    cli = home / 'tools' / 'bin' / 'cli'  # Keeps home/tools, which is then not listed.
    cli.touch()
    workspace = tmp_path / 'elsewhere' / 'ws'
    workspace.mkdir(parents=True)
    monkeypatch.setenv('HOME', str(home))
    uid = os.getuid()
    monkeypatch.setattr(os, 'getuid', lambda: uid + 1)  # Each file is then another user's.

    unreadable = unreadable_paths(workspace, tmp_path / 'b' / 'home', _REMOTE, None, str(cli), {})

    assert (home / 'tools' / 'notes').resolve() in unreadable


def test_without_owners_a_home_link_out_of_the_home_folder_is_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows has no os.getuid, so a build there denies such a link as before."""
    home = tmp_path / 'home'
    home.mkdir()
    (home / 'etc').symlink_to('/etc')
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.delattr(os, 'getuid')
    workspace = tmp_path / 'elsewhere' / 'ws'
    workspace.mkdir(parents=True)

    assert Path('/etc').resolve() in _unreadable(workspace, tmp_path)


def test_a_home_entry_with_del_in_its_name_keeps_the_codex_profile_valid(tmp_path: Path) -> None:
    """TOML refuses DEL (U+007F) as it is in a string, and Codex then refuses its config."""
    (tmp_path / 'notes\x7f').mkdir()
    workspace = tmp_path / 'ws'
    workspace.mkdir()
    home = tmp_path / 'b' / 'home'
    unreadable = unreadable_paths(workspace, home, _REMOTE, None, sys.executable, {})
    args = sandbox_args('codex', _REMOTE, 'docker', None, True, home, unreadable)

    assert (tmp_path / 'notes\x7f').resolve() in _denied('codex', args)


def test_a_link_is_denied_where_it_leads_unless_the_build_runs_on_that(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Links in the home folder and in a folder between it and the workspace."""
    home, outside = tmp_path / 'home', tmp_path / 'outside'
    monkeypatch.setenv('HOME', str(home))
    projects = home / 'projects'
    workspace, venv = projects / 'ws', projects / 'venv'
    for folder in (workspace, venv / 'lib', outside / 'data'):
        folder.mkdir(parents=True)
    (outside / '.env').write_text('not a real secret\n')
    monkeypatch.setattr('sys.prefix', str(venv))
    monkeypatch.setattr(builder_reads, 'programs', lambda binary: {})  # Found by sys.prefix.
    links = {
        projects / 'linked.env': outside / '.env',
        projects / 'not-yet': outside / 'later.env',
        home / 'data': outside / 'data',
        home / 'venv-lib': venv / 'lib',  # Lies in what the build runs on.
        projects / 'up': projects,  # Holds the workspace.
    }
    for link, target in links.items():
        link.symlink_to(target)

    unreadable = _unreadable(workspace, tmp_path)

    denied = {path.resolve() for path in (outside / '.env', outside / 'data')}
    assert denied | {outside.resolve() / 'later.env'} <= set(unreadable)
    for path in (workspace, venv, venv / 'lib', projects):
        assert path.resolve() not in unreadable, path


def test_a_link_loop_in_the_home_folder_does_not_stop_the_build(tmp_path: Path) -> None:
    """Path.resolve raises for a loop on Python 3.12 and older; a read through one fails."""
    (tmp_path / 'a').symlink_to(tmp_path / 'b')
    (tmp_path / 'b').symlink_to(tmp_path / 'a')
    workspace = tmp_path / 'ws'
    workspace.mkdir()

    assert tmp_path.resolve() / 'a' in _unreadable(workspace, tmp_path)


def test_a_program_reached_through_a_link_keeps_the_folder_its_launcher_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A launcher starts git by the path PATH found it at, ~/bin/git, a link to ~/opt."""
    git = tmp_path / 'opt' / 'git' / 'bin' / 'git'
    git.parent.mkdir(parents=True)
    git.write_text('')
    (tmp_path / 'bin').mkdir()
    (tmp_path / 'bin' / 'git').symlink_to(git)
    (tmp_path / 'other').mkdir()
    linked = str(tmp_path / 'bin' / 'git')
    monkeypatch.setattr(builder_reads, 'programs', lambda binary: {'git': linked})
    workspace = tmp_path / 'ws'
    workspace.mkdir()

    unreadable = _unreadable(workspace, tmp_path)

    assert (tmp_path / 'other').resolve() in unreadable
    assert not {(tmp_path / 'bin').resolve(), (tmp_path / 'opt').resolve()} & set(unreadable)


@pytest.mark.parametrize('agent', ['claude', 'codex'])
def test_each_cli_denies_the_home_folder_entries(agent: str, tmp_path: Path) -> None:
    """On Linux, Codex reads an entry with [ ] * ? in it as a glob, so the profile names such
    an entry as an escaped glob and all below it; Claude Code gets each path as it is."""
    entries = _plant(tmp_path)
    (tmp_path / 'notes[1]').mkdir()
    workspace = tmp_path / 'ws'
    workspace.mkdir()
    home = tmp_path / 'b' / 'home'
    unreadable = unreadable_paths(workspace, home, _REMOTE, None, sys.executable, {})

    args = sandbox_args(agent, _REMOTE, 'docker', None, True, home, unreadable)
    denied = {str(path) for path in _denied(agent, args)}

    assert {str(path.resolve()) for path in entries} <= denied
    bracketed = str((tmp_path / 'notes[1]').resolve())
    if agent == 'codex':
        glob = bracketed.replace('[1]', '[[]1[]]')
        assert {glob, f'{glob}/**'} <= denied and bracketed not in denied
    else:
        assert bracketed in denied
