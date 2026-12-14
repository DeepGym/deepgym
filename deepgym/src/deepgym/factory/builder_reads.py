"""The host files a build agent's commands may not read: logins, keys, the workspace's neighbors.

Neither CLI's sandbox limits reads by itself, so a command could read any file the user can,
such as a login in ``~/.codex`` or a key in ``~/.ssh``. Both CLIs' sandboxes deny each path
here. The rest of the home folder stays readable.
"""

import os
import sys
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit

from deepgym.cli_codex_login import codex_home
from deepgym.factory.builder_credentials import TRUST
from deepgym.factory.builder_path import programs

# Where a home folder keeps logins and keys. The home folder itself, and the folders above the
# workspace, cannot be denied whole: git checks each folder on its way to the workspace, and
# a Python reached through a link in a denied folder does not start (Codex 0.177.1, macOS).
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
    file the CLI gets in its *home*, and every other entry of each folder from the workspace's
    up to the home folder, as it is now. Those entries keep what the build needs: the build's
    folder, this Python and its environment, the folder that holds the ``deepgym`` package, the
    folder of each program the agent's launchers start and of the CLI *binary*, the certificate
    files the CLI's environment *env* names, the *history* copy and a local *source*. An entry
    that holds one of them stays readable whole. A link there is left alone, since it may lead
    to one of them. The login file of every other build in the builds folder is a pattern,
    which each CLI's arguments write in its own way.
    """
    host = Path.home().resolve()
    local = None if urlsplit(source).scheme in {'http', 'https'} else Path(source)
    needed = [
        workspace,
        home.parent,
        Path(sys.prefix),
        Path(sys.base_prefix),
        Path(__file__).parents[2],
        # The folder that holds each program, a bin folder or not.
        *(Path(program).resolve().parent for program in [*programs(binary).values(), binary]),
        # The certificate files the CLI gets for a private CA, which its commands get too.
        *(Path(env[name]) for name in TRUST if env.get(name)),
        history,
        local,
    ]
    keep = [path.resolve() for path in needed if path is not None]
    denied = [host / name for name in SECRETS] + [codex_home(os.environ), home / 'auth.json']
    for folder in workspace.resolve().parents:
        if folder == host or not folder.is_relative_to(host):
            break
        denied += (
            entry
            for entry in folder.iterdir()
            if not entry.is_symlink() and not any(path.is_relative_to(entry) for path in keep)
        )
    # Where a link leads, since a read reaches that path; each once, since Codex refuses a
    # profile that names a path twice.
    return tuple(dict.fromkeys(path.resolve() for path in denied))
