"""Each build's commands keep their temporary files in a folder of the build's own."""

import subprocess
from pathlib import Path

import pytest

from deepgym.factory.builder_temp import claude_temp, shared_claude_temp, temp_env


def test_codex_commands_get_the_workspace_temp_folder(tmp_path: Path) -> None:
    workspace, home = tmp_path / 'ws', tmp_path / 'b' / 'home'
    workspace.mkdir()

    env = temp_env('codex', workspace, home)

    tmp = workspace / '.tmp'
    assert env == {'TMPDIR': str(tmp), 'TMP': str(tmp), 'TEMP': str(tmp), 'TMPPREFIX': f'{tmp}/zsh'}
    assert tmp.stat().st_mode & 0o777 == 0o700


def test_claude_code_runs_a_file_outside_the_workspace_that_sets_them(tmp_path: Path) -> None:
    """Claude Code gives each command a TMPDIR of its own choice, whatever its variables say, and
    runs the file CLAUDE_ENV_FILE names before each command."""
    workspace, home = tmp_path / "the user's ws", tmp_path / 'b' / 'home'
    workspace.mkdir()
    home.mkdir(parents=True)

    env = temp_env('claude', workspace, home)

    script = tmp_path / 'b' / 'claude-env.sh'
    assert env == {'CLAUDE_ENV_FILE': str(script)}
    shown = subprocess.run(
        ['sh', '-c', '. "$0" && printf %s "$TMPDIR|$TMP|$TEMP|$TMPPREFIX"', str(script)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    tmp = workspace / '.tmp'
    assert shown == f'{tmp}|{tmp}|{tmp}|{tmp}/zsh' and tmp.is_dir()


def test_claude_code_gets_a_short_temp_folder_that_goes_with_the_build() -> None:
    """Up to 30 characters, Claude Code 2.1.358 gives its commands this folder. With a longer path
    they share one with every other session of the user."""
    with claude_temp() as folder:
        assert len(str(folder)) <= 30 and folder == folder.resolve()
        assert folder.stat().st_mode & 0o777 == 0o700
        (folder / 'left').mkdir()
    assert not folder.exists()


def test_the_folders_that_sessions_share_are_named_by_each_of_their_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr('os.getuid', lambda: 501)
    monkeypatch.setattr('sys.platform', 'linux')
    assert shared_claude_temp() == ['/tmp/claude', '/tmp/claude-501']
    monkeypatch.setattr('sys.platform', 'darwin')  # There /tmp is a link.
    theirs = ['/tmp/claude', '/private/tmp/claude', '/tmp/claude-501', '/private/tmp/claude-501']
    assert shared_claude_temp() == theirs
