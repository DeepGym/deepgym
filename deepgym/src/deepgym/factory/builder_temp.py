"""Give a build's commands temporary folders of the build's own, apart from other builds'."""

import shlex
from pathlib import Path
from typing import Literal

TMP_DIR = '.tmp'
"""The folder at the top of a build's workspace that holds its commands' temporary files."""
_ENV_FILE = 'claude-env.sh'
"""The file in a build's folder that Claude Code runs before each command of the build."""


def temp_env(agent: Literal['claude', 'codex'], workspace: Path, home: Path) -> dict[str, str]:
    """The variables that make the workspace's ``.tmp`` the temporary folder of a build's
    commands: ``TMPDIR``, ``TMP``, ``TEMP`` and zsh's ``TMPPREFIX``. *home* is the CLI's home.

    Codex passes them to its commands. Claude Code gives each command a temporary folder in
    /tmp that every session of the user shares, whatever its own variables say, so it runs a
    file that sets them before each command instead (``CLAUDE_ENV_FILE``), and keeps its own
    temporary files in :func:`claude_temp` (``CLAUDE_CODE_TMPDIR``). Both are in the build's
    folder, outside the workspace, where no command writes (seen with Claude Code 2.1.346).
    """
    tmp = workspace / TMP_DIR
    tmp.mkdir(mode=0o700, exist_ok=True)
    values = {**dict.fromkeys(('TMPDIR', 'TMP', 'TEMP'), str(tmp)), 'TMPPREFIX': str(tmp / 'zsh')}
    if agent == 'codex':
        return values
    claude = claude_temp(home)
    claude.mkdir(mode=0o700, exist_ok=True)
    script = home.parent / _ENV_FILE
    script.write_text(
        ''.join(f'export {name}={shlex.quote(value)}\n' for name, value in values.items()),
        encoding='utf-8',
    )
    return {'CLAUDE_CODE_TMPDIR': str(claude), 'CLAUDE_ENV_FILE': str(script)}


def claude_temp(home: Path) -> Path:
    """The folder Claude Code keeps its own temporary files in, for the CLI home *home*."""
    return home.parent / 'tmp'
