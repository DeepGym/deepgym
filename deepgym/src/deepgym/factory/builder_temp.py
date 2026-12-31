"""Give a build's commands temporary folders of the build's own, apart from other builds'."""

import os
import shlex
import shutil
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from deepgym.judge import SHORT_TEMP

TMP_DIR = '.tmp'
"""The folder at the top of a build's workspace that holds its commands' temporary files."""
_ENV_FILE = 'claude-env.sh'
"""The file in a build's folder that Claude Code runs before each command of the build."""


def temp_env(agent: Literal['claude', 'codex'], workspace: Path, home: Path) -> dict[str, str]:
    """The variables that make the workspace's ``.tmp`` the temporary folder of a build's
    commands: ``TMPDIR``, ``TMP``, ``TEMP`` and zsh's ``TMPPREFIX``. *home* is the CLI's home.

    Codex passes them to its commands. Claude Code gives each command a temporary folder in
    its own (see :func:`claude_temp`), whatever its own variables say, so it runs a file that
    sets them before each command instead (``CLAUDE_ENV_FILE``). That file is in the build's
    folder, outside the workspace, where no command writes (seen with Claude Code 2.1.346).
    """
    tmp = workspace / TMP_DIR
    tmp.mkdir(mode=0o700, exist_ok=True)
    values = {**dict.fromkeys(('TMPDIR', 'TMP', 'TEMP'), str(tmp)), 'TMPPREFIX': str(tmp / 'zsh')}
    if agent == 'codex':
        return values
    script = home.parent / _ENV_FILE
    script.write_text(
        ''.join(f'export {name}={shlex.quote(value)}\n' for name, value in values.items()),
        encoding='utf-8',
    )
    return {'CLAUDE_ENV_FILE': str(script)}


@contextmanager
def claude_temp() -> Iterator[Path]:
    """Make the folder Claude Code keeps its temporary files in (``CLAUDE_CODE_TMPDIR``), and
    remove it once the CLI has ended.

    Its commands may write there too, and Claude Code records each one's working folder there,
    but only while the path is short. With a long one, such as any in the build's folder, they
    get ``/tmp/claude-<uid>`` instead, which every session of the user shares. 30 characters
    were short and 34 long with Claude Code 2.1.358 on macOS.
    """
    folder = tempfile.mkdtemp(prefix='dgb-', dir=SHORT_TEMP)
    try:
        yield Path(folder)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def shared_claude_temp() -> list[str]:
    """The folders that every Claude Code session on this machine shares, by each of their paths,
    for no command of a build to write in. Claude Code opens the first to every command (seen with
    2.1.358), and should it go back to the second, a build's commands fail there instead."""
    tops = ('', '/private') if sys.platform == 'darwin' else ('',)
    return [f'{top}/tmp/{name}' for name in ('claude', f'claude-{os.getuid()}') for top in tops]
