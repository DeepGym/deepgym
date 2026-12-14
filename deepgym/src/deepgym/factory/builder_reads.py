"""The host files a build agent's commands may not read: logins, keys, the home folder's entries.

Neither CLI's sandbox limits reads by itself, so a command could read any file the user can,
such as a login in ``~/.codex`` or a key in ``~/.ssh``. Both CLIs' sandboxes deny each path
here. What the build runs on stays readable.
"""

import os
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from urllib.parse import urlsplit

from deepgym.cli_codex_login import codex_home
from deepgym.factory.builder_credentials import TRUST
from deepgym.factory.builder_path import programs

# Where a home folder keeps logins and keys, denied whether they exist yet or not, also inside
# an entry of the home folder that stays readable. The home folder itself, and the folders
# above the workspace, cannot be denied whole: git checks each folder on its way to the
# workspace, and a Python reached through a link in a denied folder does not start (Codex
# 0.177.1, macOS).
SECRETS = (
    '.ssh',
    '.aws',
    '.config/gcloud',
    '.config/gh',
    '.gnupg',
    '.netrc',
    '.git-credentials',
    '.docker',
    '.kube',
    '.npmrc',
    '.pypirc',
    'Library/Keychains',
    '.claude',
    '.claude.json',
    '.codex',
    '.azure',
    '.terraform.d/credentials.tfrc.json',
    '.vault-token',
    '.cargo/credentials.toml',
    '.cargo/credentials',
    '.m2/settings.xml',
    '.gradle/gradle.properties',
    '.config/rclone',
    '.config/git/credentials',
    '.zsh_history',
    '.zsh_sessions',
    '.bash_history',
    '.gemini',
    '.local/share/opencode',
    '.modal.toml',
    '.cache/huggingface/token',
    '.huggingface',
    '.config/github-copilot',
    '.pgpass',
    '.boto',
    '.s3cfg',
)


def unreadable_paths(
    workspace: Path,
    home: Path,
    source: str,
    history: Path | None,
    binary: str,
    env: Mapping[str, str],
) -> tuple[Path, ...]:
    """Return the paths a build's commands may not read, whether they exist yet or not.

    They are the :data:`SECRETS` in the host's home folder, the host Codex's home, the login
    file the CLI gets in its *home*, and every other entry of the home folder (unless it is the
    filesystem root) and of each folder between it and the workspace, as they are now. Those
    entries keep what the build needs: the build's folder, this Python and its environment, the
    folder that holds the ``deepgym`` package, the folder of each program the agent's launchers
    start and of the CLI *binary*, the certificate files the CLI's environment *env* names, the
    *history* copy and a local *source*. An entry that holds one of them stays readable whole.
    A link there is denied where it leads, unless that holds or lies in one of them or is the
    system's (see :func:`_system`). The login file of every other build in the builds folder
    is a pattern, which each CLI's arguments write in its own way.
    """
    host = _real(Path.home())
    local = None if urlsplit(source).scheme in {'http', 'https'} else Path(source)
    needed = [
        workspace,
        home.parent,
        Path(sys.prefix),
        Path(sys.base_prefix),
        Path(__file__).parents[2],
        # The folder that holds each program, a bin folder or not, both the one a launcher
        # names it in and the one it is in once its links are followed.
        *(
            folder
            for program in [*programs(binary).values(), binary]
            for folder in (Path(program).parent, _real(Path(program)).parent)
        ),
        # The certificate files the CLI gets for a private CA, which its commands get too.
        *(Path(env[name]) for name in TRUST if env.get(name)),
        history,
        local,
    ]
    keep = [_real(path) for path in needed if path is not None]
    denied = [host / name for name in SECRETS] + [codex_home(os.environ), home / 'auth.json']
    folders = [folder for folder in _real(workspace).parents if folder.is_relative_to(host)]
    if not folders and host.is_dir():  # A workspace outside the home folder.
        folders = [host]
    for folder in folders:
        if folder != folder.parent:  # Not the filesystem root, the HOME of some containers.
            denied += _neighbors(folder, keep, host)
    # Where a link leads, since a read reaches that path; each once, since Codex refuses a
    # profile that names a path twice.
    return tuple(dict.fromkeys(map(_real, denied)))


def _neighbors(folder: Path, keep: Sequence[Path], host: Path) -> Iterator[Path]:
    """Each entry of *folder* that holds no *keep* path, and where each link in it leads unless
    that holds or lies in one, or is the system's (outside the home folder *host*)."""
    for entry in folder.iterdir():
        target = _real(entry)
        if any(path.is_relative_to(target) for path in keep):
            continue
        if entry.is_symlink() and (
            _system(target, host) or any(target.is_relative_to(path) for path in keep)
        ):
            continue
        yield target


def _system(path: Path, host: Path) -> bool:
    """Whether *path* is outside the home folder *host* and another user's, as /tmp and /etc
    are: commands need them, for Claude Code's temporary files and the certificates."""
    if not hasattr(os, 'getuid'):  # Windows: no owner to compare, so denied as before.
        return False
    try:
        return not path.is_relative_to(host) and path.stat().st_uid != os.getuid()
    except OSError:  # Nothing there yet, or nothing the user may look at: denied.
        return False


def _real(path: Path) -> Path:
    """*path* with its links followed. A link loop stays as it is, where Path.resolve raises
    on Python 3.12 and older."""
    return Path(os.path.realpath(path))
