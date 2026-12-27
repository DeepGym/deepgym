"""Let the authoring agent read Git history without running programs a source repo names.

A repository's config can name programs that ``git log`` and ``git show`` start:
fsmonitor, diff and textconv drivers, a submodule's own diff, signature checks and a
partial clone's fetch command. The agent never reads a local source's own ``.git``: it
reads a fresh clone, which writes its own config and leaves submodules out. Command-line
settings and deny rules also cover what a clone the agent makes itself could add.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

HISTORY = 'deepgym-history-'
"""How the name of the folder with the copy of the source's history starts."""
HISTORY_ENV = 'DEEPGYM_BUILD_HISTORY'
"""What names that folder to a command of the agent's: ``deepgym new --from`` reads it."""
_ALLOW = re.compile(r'git config --global --add safe\.directory .+')
"""What git advises for a repository of another user, whatever its language. The folder is the one
that it looks at, quoted for a shell."""
# Git reads config only from the repository and never fetches a missing object.
ENV = {'GIT_CONFIG_NOSYSTEM': '1', 'GIT_CONFIG_GLOBAL': os.devnull, 'GIT_NO_LAZY_FETCH': '1'}
# A build agent's commits name the builder, never the host user (whose account name git
# takes when no config names one).
_NAME, _EMAIL = 'DeepGym builder', 'builder@deepgym.invalid'
IDENTITY = {
    f'GIT_{role}_{part}': value
    for role in ('AUTHOR', 'COMMITTER')
    for part, value in (('NAME', _NAME), ('EMAIL', _EMAIL))
}
_PINS = (
    'core.fsmonitor=false',
    'core.hooksPath=/dev/null',
    'diff.submodule=short',
    'log.showSignature=false',
    *(f'gpg.{kind}program=false' for kind in ('', 'openpgp.', 'ssh.', 'x509.')),
)
COMMANDS = (
    'log --no-ext-diff --no-textconv',
    'show --no-ext-diff --no-textconv',
    'ls-tree',
    'rev-parse',
)
# Options that turn a pinned program back on, %G placeholders, which check signatures, and
# --output, which writes a file. Git rejects abbreviations of these options.
DENIED = ('--ext-diff', '--textconv', '--show-signature', '--submodule', '--output', '%G')


def write_config(home: Path) -> None:
    """Give git in the agent's *home* the builder's identity and no credential helper.

    The commands of Claude Code get no ``GIT_CONFIG_GLOBAL``, so their git reads this
    file. Its empty helper clears any helper the system config names (the macOS keychain, say),
    and git never takes an identity from the account.
    """
    (home / '.gitconfig').write_text(
        f'[user]\n\tname = {_NAME}\n\temail = {_EMAIL}\n\tuseConfigOnly = true\n'
        '[credential]\n\thelper =\n',
        encoding='utf-8',
    )


def git_prefix(history: Path | None) -> str:
    """The fixed start of each git command the agent may run; *history* pins the repo."""
    where = (
        [f'--git-dir={history / ".git"}', f'--work-tree={history}'] if history is not None else []
    )
    return shlex.join(['git', '--no-pager', *where, *(arg for pin in _PINS for arg in ('-c', pin))])


def repository(source: str) -> Path | None:
    """The Git repository around a local *source*; None for a web source or an untracked one."""
    path = Path(source)
    folders = () if urlsplit(source).scheme in {'http', 'https'} else (path, *path.parents)
    return next((folder for folder in folders if (folder / '.git').exists()), None)


def _own_safe_directories() -> bytes:
    """A git config with the person's own ``safe.directory`` entries and none of their other
    settings: which repositories of another user git may read is for them to say.

    An entry names a repository, and a clone looks at the ``.git`` in it, so both are listed. An
    empty entry takes back the ones before it.
    """
    asked = ['git', 'config', '--show-scope', '-z', '--get-all', 'safe.directory']
    said = subprocess.run(asked, capture_output=True, check=False).stdout.split(b'\0')
    own = [
        value
        for scope, value in zip(said[::2], said[1::2])
        if scope in (b'system', b'global', b'command')  # A repository cannot vouch for itself.
    ]
    lines = [b'[safe]']
    for entry in own:
        quoted = entry.replace(b'\\', b'\\\\').replace(b'"', b'\\"').replace(b'\n', b'\\n')
        lines.append(b'directory = "%s"' % quoted)
        if entry:
            lines.append(b'directory = "%s/.git"' % quoted)
    return b'\n'.join(lines) + b'\n'


@contextmanager
def _own_env(folder: Path | None = None) -> Iterator[dict[str, str]]:
    """The environment for a git command of the builder's own, which reads none of the person's
    settings but ``safe.directory``. A file in *folder* holds that one meanwhile."""
    env = {key: value for key, value in os.environ.items() if not key.startswith('GIT_')}
    with tempfile.NamedTemporaryFile(dir=folder) as config:
        config.write(_own_safe_directories())
        config.flush()
        yield {**env, **ENV, 'GIT_CONFIG_GLOBAL': config.name}


def _why(said: str) -> str:
    """Why git failed, from what it *said*."""
    if allow := _ALLOW.search(said):
        return (
            'another user owns it, and Git reads such a repository only if you allow it. If you '
            f'trust it, run: {allow[0]}'
        )
    return said.strip()


def read_git(repo: Path, *args: str, stdin: bytes | None = None) -> bytes:
    """What a git command that only reads says of *repo*. It starts no program that the config of
    *repo* names, and takes a path as it is written.

    Raises:
        ValueError: If git fails, with the reason, or is not there.
    """
    pins = [arg for pin in _PINS for arg in ('-c', pin)]
    argv = ['git', '-C', str(repo), '--no-pager', '--literal-pathspecs', *pins, *args]
    try:
        with _own_env() as env:
            done = subprocess.run(argv, env=env, input=stdin, capture_output=True, check=False)
    except OSError as exc:
        raise ValueError(f'could not run git: {exc}') from exc
    if done.returncode:
        raise ValueError(_why(done.stderr.decode('utf-8', 'replace')) or f'git {args[0]} failed')
    return done.stdout


@contextmanager
def source_history(repo: Path | None, folder: Path) -> Iterator[Path | None]:
    """Clone the source's Git repository *repo* into *folder*, the build's own; None without one.

    The clone has no checkout, so no filter runs and no submodule repository exists. It is not in
    the system's temporary folder: on Linux that is /tmp, which Codex keeps from its commands with
    all it holds (0.177.4). A home folder on a network disk may hold on to a file of the copy: that
    stops no build, and a later one removes what is left.
    """
    if repo is None:
        yield None
        return
    with tempfile.TemporaryDirectory(
        prefix=HISTORY, dir=folder, ignore_cleanup_errors=True
    ) as copy:
        clone = ['clone', '--quiet', '--no-local', '--no-hardlinks', '--no-recurse-submodules']
        try:
            with _own_env(folder) as env:
                done = subprocess.run(
                    ['git', *clone, '--no-checkout', '--', str(repo), copy],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
        except OSError as exc:
            raise ValueError(f'Could not run git to copy the history of {repo}: {exc}') from exc
        if done.returncode:
            raise ValueError(f'Could not copy the Git history of {repo}: {_why(done.stderr)}')
        yield Path(copy)


def allowed_git(history: Path | None, remote: bool) -> list[str]:
    """Claude Code Bash rules: git on the history copy, or cd and git in a remote's clone."""
    if history is None and not remote:
        return []
    # A * in a rule matches any text, in quotes too; \* matches a * (Claude Code 2.1.346).
    prefix = git_prefix(history).replace('*', '\\*')
    rules = [f'Bash({prefix} {command} *)' for command in COMMANDS]
    # Without a copy the agent clones the remote itself and works inside it. A local
    # source gets no cd, so git never starts inside its working tree and submodules.
    return [*rules, 'Bash(cd *)'] if history is None else rules


def git_prompt(history: Path | None, remote: bool) -> str:
    """How the launch prompt tells the agent to read history."""
    if history is not None:
        where = f' The source Git history is a fresh copy at {history}. From any directory, run'
    elif remote:
        where = ' For Git history, clone the source repository, cd into the clone and run'
    else:
        return ''
    commands = ', '.join(f'`{command}`' for command in COMMANDS)
    return (
        f'{where} `{git_prefix(history)} COMMAND ...`, where COMMAND is {commands}. Use log -p '
        'or show to see changes. git diff, ' + ', '.join(DENIED) + ' are not available.'
    )
