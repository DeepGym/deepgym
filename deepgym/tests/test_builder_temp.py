"""Each build's commands keep their temporary files in a folder of the build's own."""

import subprocess
from pathlib import Path

from deepgym.factory.builder_temp import claude_temp, temp_env


def test_codex_commands_get_the_workspace_temp_folder(tmp_path: Path) -> None:
    workspace, home = tmp_path / 'ws', tmp_path / 'b' / 'home'
    workspace.mkdir()

    env = temp_env('codex', workspace, home)

    tmp = workspace / '.tmp'
    assert env == {'TMPDIR': str(tmp), 'TMP': str(tmp), 'TEMP': str(tmp), 'TMPPREFIX': f'{tmp}/zsh'}
    assert tmp.stat().st_mode & 0o777 == 0o700


def test_claude_code_runs_a_file_outside_the_workspace_that_sets_them(tmp_path: Path) -> None:
    """Claude Code gives each command a TMPDIR that every session of the user shares, whatever
    its own variables say, and runs the file CLAUDE_ENV_FILE names before each command. Its
    own temporary files go in the build's folder too."""
    workspace, home = tmp_path / "the user's ws", tmp_path / 'b' / 'home'
    workspace.mkdir()
    home.mkdir(parents=True)

    env = temp_env('claude', workspace, home)

    script = tmp_path / 'b' / 'claude-env.sh'
    assert env == {'CLAUDE_CODE_TMPDIR': str(claude_temp(home)), 'CLAUDE_ENV_FILE': str(script)}
    assert claude_temp(home) == tmp_path / 'b' / 'tmp' and claude_temp(home).is_dir()
    shown = subprocess.run(
        ['sh', '-c', '. "$0" && printf %s "$TMPDIR|$TMP|$TEMP|$TMPPREFIX"', str(script)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    tmp = workspace / '.tmp'
    assert shown == f'{tmp}|{tmp}|{tmp}|{tmp}/zsh' and tmp.is_dir()
