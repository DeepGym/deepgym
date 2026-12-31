"""Codex's sandbox arguments: a permission profile that confines the commands of a build."""

from __future__ import annotations

import re
import sys
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from urllib.parse import urlsplit

from deepgym.cli_codex_login import toml_value
from deepgym.factory.builder_git import ENV, HISTORY_ENV, IDENTITY

_CODEX_PROFILE = 'deepgym_build'
# In a Codex glob * ? [ ] { } and a backslash are special (Codex 0.177.1).
_GLOB_CHARACTER = re.compile(r'([\\\[\]{}*?])')
# The variables Codex passes its shell commands: authoring_env sets each one, and the build the
# channel and the history.
_CODEX_SHELL = [
    *('PATH', 'HOME', 'TMPDIR', 'TEMP', 'TMP', 'TMPPREFIX', 'GIT_CEILING_DIRECTORIES'),
    *('DEEPGYM_BUILD_CHANNEL', HISTORY_ENV, 'DEEPGYM_QA_DIR', *ENV, *IDENTITY),
]
# A folder Codex lets commands read and write on macOS unless it is denied (Codex 0.177.1).
_VAR_TMP = '/private/var/tmp'
# A host with hooks gets nothing over plain HTTP, no request that no hook names, and none with one
# of these in its path, or with a % that no two hex digits follow (Codex 0.180.0).
_NOT_WITH_HOOKS = re.compile(r'%(?:25|2F|3B|5C|(?![0-9A-F]{2}))|[;\\]', re.IGNORECASE)
# On Linux, commands of an older release get nothing from a host whose certificate is from a private
# authority, and before 0.151.0 nothing from any host.
_FIRST_AT_ADDRESSES = (0, 157, 0)


def codex_args(
    source: str, home: Path, readable: Sequence[Path], unreadable: Sequence[Path]
) -> list[str]:
    """A permission profile: the workspace is the only writable root, the host of the *source* the
    only peer (see :func:`_network`), and a command reads only the system's folders and the
    *readable* paths, and in those no *unreadable* path nor the login copy of any build in its
    builds folder."""
    # The CLI reads its login itself, outside the sandbox. Its commands read nothing at first,
    # then Codex's own list of the system's folders and each *readable* path. Codex reads a
    # link there as where it leads, which can hold more than the link, so it gets none. In a
    # path's table form, * ? [ ] are themselves, where an entry would read them as a glob. On
    # macOS Codex also lets commands read and write /tmp and /var/tmp, unless they are denied.
    # authoring_env points TMPDIR into the workspace, which leaves it the only writable root.
    # On Linux Codex would look for the files of a pattern before each command, and start none
    # when a file goes away meanwhile (0.180.0). There no build reads a folder that holds them: see
    # check_apart.
    others = f'{_in_glob(home.resolve().parent.parent)}/*/home/auth.json'
    filesystem: dict[str, object] = {
        ':root': 'deny',
        ':minimal': 'read',
        ':slash_tmp': 'deny',
        **({_VAR_TMP: 'deny'} if sys.platform == 'darwin' else {}),
        **{str(path): {'.': 'read'} for path in readable if not path.is_symlink()},
        **({} if sys.platform == 'linux' else {others: 'deny'}),
        **{str(path): {'.': 'deny'} for path in unreadable},
    }
    return [
        'exec',
        '--json',
        '--skip-git-repo-check',
        # The user's own config and command rules could each widen the profile below.
        '--ignore-user-config',
        '--ignore-rules',
        # What the profile below refuses fails: Codex asks no person and no model to allow it. An
        # organization's rules for Codex can forbid that policy. Then Codex asks a person, and a
        # headless build has none.
        '-c',
        'approval_policy="never"',
        '-c',
        'approvals_reviewer="user"',
        # With a ChatGPT login, Codex's apps add an MCP server, codex_apps, that the profile
        # below does not cover, and Codex lists the account's installed plugins at start.
        '-c',
        'features.apps=false',
        '-c',
        'features.plugins=false',
        # The profile covers no web search either, which runs at OpenAI. And no switch set on a
        # server may change the sandbox: Codex 0.180.0 would ask for them at its start.
        '-c',
        'web_search="disabled"',
        '-c',
        'features.statsig_gates=false',
        '-c',
        f'default_permissions="{_CODEX_PROFILE}"',
        '-c',
        f'permissions.{_CODEX_PROFILE}.extends=":workspace"',
        '-c',
        f'permissions.{_CODEX_PROFILE}.filesystem={toml_value(filesystem)}',
        '-c',
        f'permissions.{_CODEX_PROFILE}.network={toml_value(_network(source))}',
        '-c',
        'features.network_proxy=true',
        '-c',
        f'shell_environment_policy.include_only={toml_value(_CODEX_SHELL)}',
        # A login shell would put the system's /etc/paths, such as /usr/local/bin, ahead of
        # the build's launchers on the agent's PATH (seen with Codex 0.177.1 on macOS).
        '-c',
        'allow_login_shell=false',
        # The workspace is the project root, so no AGENTS.md of a repository around it loads.
        '-c',
        'project_root_markers=[]',
    ]


def release_needed(source: str, banner: str) -> str:
    """The oldest release of Codex that builds from *source*, if the one that says *banner* is its
    version is older, else ''."""
    version = tuple(map(int, re.findall(r'\d+', banner)[:3]))
    if urlsplit(source).hostname is None or version >= _FIRST_AT_ADDRESSES:
        return ''
    return '.'.join(map(str, _FIRST_AT_ADDRESSES))


def lets_git_clone(source: str) -> bool:
    """Whether the agent's commands can clone a repository from the host of a *source* at an
    address. Only hooks let a clone through, and the source itself has to stay readable."""
    url = urlsplit(source)
    return url.scheme == 'https' and not _NOT_WITH_HOOKS.search(url.path)


def reads_only(source: str) -> str:
    """What the agent's commands get from the host of a *source* at an address and what they do
    not, for the agent and for the person whose build has no gym. '' for a local source."""
    host = urlsplit(source).hostname
    if host is None:
        return ''
    if lets_git_clone(source):
        return (
            f"Codex's commands can only read from {host}: pages and files, and repositories with "
            'git clone without --filter. A POST is refused with a 403, and so is a URL at http:// '
            'or with %2F in its path.'
        )
    return (
        f"Codex's commands can only read pages and files from {host}. A POST is refused, and so is "
        'git clone.'
    )


def _network(source: str) -> dict[str, object]:
    """What the agent's commands may send: nothing with a local *source*. The host of one at an
    address gets the requests that read from it, and those of a git clone where
    :func:`lets_git_clone` says so. Codex's own model traffic is not sandboxed."""
    host = urlsplit(source).hostname
    if host is None:
        return {'enabled': False}
    network = {'enabled': True, 'allow_local_binding': False, 'domains': {host: 'allow'}}
    if not lets_git_clone(source):
        return {**network, 'mode': 'limited'}  # GET, HEAD and OPTIONS
    # Each hook needs an action: no source has a use for this header.
    hook = {'host': host, 'action': ['pass']}
    hooks = {
        'read': {**hook, 'methods': ['GET', 'HEAD'], 'path_prefixes': ['/']},
        'clone': {**hook, 'methods': ['POST'], 'path_prefixes': ['pattern:/**/git-upload-pack']},
    }
    actions = {'pass': {'strip_request_headers': ['proxy-authorization']}}
    return {**network, 'mode': 'full', 'mitm': {'actions': actions, 'hooks': hooks}}


def in_sandbox(args: Sequence[str], workspace: Path, *command: str) -> list[str]:
    """The arguments that run *command* in *workspace* in the sandbox that the *args* of
    :func:`codex_args` give an agent's commands, with no session and no model."""
    options = [part for flag, value in pairwise(args) if flag == '-c' for part in (flag, value)]
    return ['sandbox', '-P', _CODEX_PROFILE, '-C', str(workspace), *options, '--', *command]


def _in_glob(path: Path) -> str:
    """*path* as part of a Codex glob: each character a glob reads in a special way becomes a
    class of that one character."""
    return _GLOB_CHARACTER.sub(r'[\1]', str(path))
