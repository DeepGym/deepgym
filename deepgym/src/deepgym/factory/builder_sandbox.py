"""Name the CLIs that may author a gym and the sandbox arguments each one starts with.

The builder starts a CLI only in a sandbox the agent cannot widen: writes stay in the
workspace, its shell reaches the source host at most, and the commands it runs never get
the provider key. A CLI, or a build mode of one, that cannot be held to that is refused.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Literal, get_args
from urllib.parse import urlsplit

from deepgym.cli_codex_login import toml_value
from deepgym.factory.builder_git import DENIED, ENV, IDENTITY, allowed_git
from deepgym.factory.builder_github import github_repository, pages_only
from deepgym.factory.builder_source import AgentRefusedError
from deepgym.factory.builder_source import check_source as check_source
from deepgym.factory.builder_system import system_paths
from deepgym.factory.builder_temp import claude_temp

AgentName = Literal['claude', 'codex']
# The fetch the builder names and allows: http and https only. Claude Code refuses a word that
# starts with =, as in --proto =http,https, as zsh equals expansion in any shell (seen with
# Claude Code 2.1.346).
CURL = 'curl -fsSL --proto -all,http,https'
_CODEX_PROFILE = 'deepgym_build'
# In a Codex glob * ? [ ] { } and a backslash are special (Codex 0.177.1).
_GLOB_CHARACTER = re.compile(r'([\\\[\]{}*?])')
# The variables Codex passes its shell commands: authoring_env sets each one.
_CODEX_SHELL = [
    *('PATH', 'HOME', 'TMPDIR', 'TEMP', 'TMP', 'TMPPREFIX', 'GIT_CEILING_DIRECTORIES'),
    *('DEEPGYM_BUILD_CHANNEL', 'DEEPGYM_QA_DIR', *ENV, *IDENTITY),
]
# A folder Codex lets commands read and write on macOS unless it is denied (Codex 0.177.1).
_VAR_TMP = '/private/var/tmp'
# CLIs the builder never starts, each with the reason.
_REFUSED: Mapping[str, str] = MappingProxyType(
    {
        'opencode': (
            'opencode cannot author a gym. It does not sandbox the commands its agent runs: '
            'its security policy says its permission rules are not isolation.'
        ),
        'gemini': (
            'Gemini CLI cannot author a gym. Its shell sandbox is off by default and cannot '
            'limit the network to one host. With it on, a headless run waits for a person '
            'after any command the sandbox denies, and the one mode that never waits gives '
            'every command the network (seen with Gemini CLI 0.72.0).'
        ),
    }
)
_CODEX_NEEDS_HEADLESS = (
    'Codex can author a gym only with --headless. Its terminal UI always loads your own '
    'Codex config, command rules and MCP servers, and any of them can reach outside the '
    'sandbox. Only its headless command can leave them out (seen with Codex 0.172.0).'
)
# Claude Code reads a Read rule as a pattern (seen with Claude Code 2.1.346). A backslash makes
# [, ] or * match itself, and a backslash is written as four, as the rule's text turns two into
# one first. No form matched a ? alone.
_PATTERN = re.compile(r'([\[\]*])')


def check_agent(agent: str, headless: bool) -> None:
    """Refuse a CLI, or a build mode of one, that the builder does not start.

    Raises:
        AgentRefusedError: With the reason.
    """
    if reason := _REFUSED.get(agent):
        raise AgentRefusedError(f'{reason} Use --agent claude or --agent codex.')
    if agent not in get_args(AgentName):
        raise AgentRefusedError(f'Unknown agent {agent!r}. Use --agent claude or --agent codex.')
    if agent == 'codex' and not headless:
        raise AgentRefusedError(_CODEX_NEEDS_HEADLESS)


def sandbox_args(
    agent: AgentName,
    source: str,
    mode: str,
    history: Path | None,
    headless: bool,
    home: Path,
    readable: Sequence[Path],
    unreadable: Sequence[Path],
) -> list[str]:
    """Allow workspace edits, source inspection and workspace-scoped QA requests.

    Claude Code gets the same sandbox in both build modes. Headless, it refuses a command
    these arguments do not allow. In a terminal it asks the person there, and a command they
    approve still runs in the sandbox. In both CLIs a command reads only the system's folders
    and the *readable* paths, and in those no *unreadable* path nor the login copy of any build
    in its builds folder. *home* is the CLI's own home.
    """
    host = urlsplit(source).hostname  # None for a local source.
    if agent == 'codex':
        return _codex_args(host, home, readable, unreadable)
    return _claude_args(source, host, mode, history, headless, home, readable, unreadable)


def source_origin(source: str) -> str:
    """The origin of an HTTP(S) *source*: the scheme in lowercase, and the host and port as
    written there. Claude Code's rules match that text, case and all."""
    url = urlsplit(source)
    return f'{url.scheme}://{url.netloc}'


def claude_command_notes(source: str) -> str:
    """What the launch prompt tells Claude Code no rule allows, for an HTTP(S) source how to
    save a download, and for a source in a GitHub repository where its request and fix are.
    The rules match a command's text, so a quoted URL or a curl option of the agent's own
    needs an approval, which a headless build refuses (seen with Claude Code 2.1.346)."""
    notes = (
        ' No rule lets a command run mkdir, rm, mv or cp: make and change files with the file '
        'tools, and keep them in the workspace, not in $TMPDIR.'
    )
    if urlsplit(source).scheme in {'http', 'https'}:
        notes += ' Write a URL unquoted, and save a download in the workspace with > FILE.'
    if repository := github_repository(source):
        notes += (
            ' For the request and its fix, WebFetch can also read the pages under '
            f'{repository}/: its issues, pull requests and commits.'
        )
    return notes


def _codex_args(
    host: str | None, home: Path, readable: Sequence[Path], unreadable: Sequence[Path]
) -> list[str]:
    """A permission profile: the workspace is the only writable root, *host* the only peer,
    and a command reads only the system's folders and the *readable* paths, and in those no
    *unreadable* path nor the login copy of any build in its builds folder."""
    # Codex's own model traffic is not sandboxed; its shell reaches only the source host.
    network: dict[str, object] = (
        {'enabled': True, 'mode': 'full', 'allow_local_binding': False, 'domains': {host: 'allow'}}
        if host
        else {'enabled': False}
    )
    # The CLI reads its login itself, outside the sandbox. Its commands read nothing at first,
    # then Codex's own list of the system's folders and each *readable* path. Codex reads a
    # link there as where it leads, which can hold more than the link, so it gets none. In a
    # path's table form, * ? [ ] are themselves, where an entry would read them as a glob. On
    # macOS Codex also lets commands read and write /tmp and /var/tmp, unless they are denied.
    # authoring_env points TMPDIR into the workspace, which leaves it the only writable root.
    others = f'{_in_glob(home.resolve().parent.parent)}/*/home/auth.json'
    filesystem: dict[str, object] = {
        ':root': 'deny',
        ':minimal': 'read',
        ':slash_tmp': 'deny',
        **({_VAR_TMP: 'deny'} if sys.platform == 'darwin' else {}),
        **{str(path): {'.': 'read'} for path in readable if not path.is_symlink()},
        others: 'deny',
        **{str(path): {'.': 'deny'} for path in unreadable},
    }
    return [
        'exec',
        '--json',
        '--skip-git-repo-check',
        # The user's own config and command rules could each widen the profile below.
        '--ignore-user-config',
        '--ignore-rules',
        # With a ChatGPT login, Codex's apps add an MCP server, codex_apps, that the profile
        # below does not cover, and Codex lists the account's installed plugins at start.
        '-c',
        'features.apps=false',
        '-c',
        'features.plugins=false',
        '-c',
        f'default_permissions="{_CODEX_PROFILE}"',
        '-c',
        f'permissions.{_CODEX_PROFILE}.extends=":workspace"',
        '-c',
        f'permissions.{_CODEX_PROFILE}.filesystem={toml_value(filesystem)}',
        '-c',
        f'permissions.{_CODEX_PROFILE}.network={toml_value(network)}',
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


def _in_glob(path: Path) -> str:
    """*path* as part of a Codex glob: each character a glob reads in a special way becomes a
    class of that one character."""
    return _GLOB_CHARACTER.sub(r'[\1]', str(path))


def _source_rules(source: str, host: str | None) -> list[str]:
    """What Claude Code may do with the source unasked: read a local one, fetch a remote one."""
    if host is None:
        # The file tools ask before a read outside the workspace. Headless, that is a refusal.
        # Two leading slashes mark an absolute path in a rule.
        path = _PATTERN.sub(r'\\\1', source.replace('\\', '\\' * 4))
        return [f'Read(/{path}/**)' if Path(source).is_dir() else f'Read(/{path})']
    # Options end at `--`, so no --upload-pack, -c, --config or --output can follow.
    origin = source_origin(source)
    return [
        f'Bash(git clone -- {origin}/*)',
        f'Bash({CURL} -- {origin}/*)',
        *(f'WebFetch(domain:{name})' for name in (host, *pages_only(source))),
    ]


def _claude_args(
    source: str,
    host: str | None,
    mode: str,
    history: Path | None,
    headless: bool,
    home: Path,
    readable: Sequence[Path],
    unreadable: Sequence[Path],
) -> list[str]:
    """The shell sandbox with no unsandboxed fallback, and the tool uses that need no prompt."""
    allow = [
        # authoring_env's scrub variable makes Claude Code ignore --permission-mode, so a
        # rule is what lets the file tools edit the workspace with nobody there to ask.
        'Edit(./**)',
        # No rule for mkdir, rm, mv or cp: Claude Code lets them write outside the workspace,
        # in its own temp folder (seen with Claude Code 2.1.346).
        'Bash(deepgym --help)',
        'Bash(deepgym qa --help)',
        'Bash(deepgym new *)',
        f'Bash(deepgym qa envs/* --mode {mode})',
        f'Bash(deepgym qa envs/* --mode {mode} --mutants)',
        *allowed_git(history, remote=bool(host)),
        *_source_rules(source, host),
    ]
    # Strict: any other host is refused, and a person in a terminal is not asked.
    network: dict[str, object] = {'allowedDomains': [host] if host else [], 'strictAllowlist': True}
    if pages := pages_only(source):
        # Claude Code adds each WebFetch host to the shell's allowlist. Denied there, a host is
        # out of the shell's reach and WebFetch still reads it (seen with Claude Code 2.1.346).
        network['deniedDomains'] = pages
    settings = {
        'sandbox': {
            'enabled': True,
            'failIfUnavailable': True,
            'allowUnsandboxedCommands': False,
            'autoAllowBashIfSandboxed': False,
            'network': network,
            # A command a person approves in a terminal runs here too. It reads nothing at
            # first, then the system's folders, the *readable* paths and Claude Code's own
            # temporary folder, and in those none of the paths denied after /. An allowed
            # entry wins over a denied folder that holds it, and a denied entry inside an
            # allowed folder stays denied. Claude Code reads [ ] * ? in an entry as a pattern,
            # which still denies the path; escaped, an entry no longer denied it (seen with
            # Claude Code 2.1.346).
            'filesystem': {
                'denyRead': [
                    '/',
                    f'{home.resolve().parent.parent}/*/home/auth.json',
                    *(str(path) for path in unreadable),
                ],
                'allowRead': [
                    *system_paths(),
                    *(str(path) for path in readable),
                    str(claude_temp(home)),
                ],
            },
        },
        'permissions': {
            # Each rule is one string here. Claude Code cut an --allowedTools value at a space or
            # comma after a ): the rule for a source `a (1) b` let the file tools read `a (1`,
            # not the source (seen with Claude Code 2.1.346).
            'allow': allow,
            'deny': [f'Bash(git *{denied}*)' for denied in DENIED],
            # The file tools are outside the shell sandbox. This keeps their writes in the
            # workspace too, whoever approves them.
            'blockWritesOutsideWorkingDirectories': True,
        },
    }
    sandbox = [
        '--setting-sources',
        '',
        '--strict-mcp-config',
        '--tools',
        'Bash,Read,Write,Edit,Glob,Grep,WebFetch',
        '--settings',
        json.dumps(settings),
    ]
    if not headless:
        return sandbox
    # Printing events is the only difference: with nobody there, Claude Code refuses
    # whatever these arguments do not allow.
    return ['--print', '--verbose', '--output-format', 'stream-json', *sandbox]
