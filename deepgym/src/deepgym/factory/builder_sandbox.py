"""Name the CLIs that may author a gym and the sandbox arguments each one starts with.

The builder starts a CLI only in a sandbox the agent cannot widen: writes stay in the
workspace, its shell reaches the source host at most, and the commands it runs never get
the provider key. A CLI, or a build mode of one, that cannot be held to that is refused.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Literal, get_args
from urllib.parse import urlsplit

from deepgym.cli_codex_login import toml_value
from deepgym.factory.builder_git import DENIED, ENV, IDENTITY, allowed_git

AgentName = Literal['claude', 'codex']
_CODEX_PROFILE = 'deepgym_build'
# Codex reads a permission entry as a glob when it has one of * ? [ ] in it, and in a glob
# { } and a backslash are special too (Codex 0.177.1).
_GLOB = re.compile(r'[*?\[\]]')
_GLOB_CHARACTER = re.compile(r'([\\\[\]{}*?])')
# The variables Codex passes its shell commands: authoring_env sets each one.
_CODEX_SHELL = [
    *('PATH', 'HOME', 'TMPDIR', 'TEMP', 'TMP', 'GIT_CEILING_DIRECTORIES'),
    *('DEEPGYM_BUILD_CHANNEL', 'DEEPGYM_QA_DIR', *ENV, *IDENTITY),
]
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
_UNNAMED_SOURCE = (
    'Claude Code cannot author a gym from a local source with ? in its path. Its permission '
    'rules read ? as any character, so no rule lets its file tools read that source alone '
    '(seen with Claude Code 2.1.346). Move or rename the source so that its path has no ?, '
    'then build again.'
)
_SPACE_ENDED_SOURCE = (
    'Claude Code cannot author a gym from a local source with a name in its path that ends in '
    'whitespace or in U+FEFF, a character that does not show. Its file tools ask before they '
    'read such a path or read the path without that ending instead, and a permission rule for '
    'it lets them read that other path (seen with Claude Code 2.1.346). Move or rename the '
    'source so that no name in its path ends in whitespace or U+FEFF, then build again.'
)
_DOT_ENDED_SOURCE = (
    'Claude Code cannot author a gym from a local source with a name in its path that ends in '
    'a dot. Its file tools ask before each read of such a path, even with a permission rule '
    'that allows it (seen with Claude Code 2.1.346). Move or rename the source so that no name '
    'in its path ends in a dot, then build again.'
)
_ESCAPED_PAREN_SOURCE = (
    'Claude Code cannot author a gym from a local source with \\( or \\) in its path. The '
    'permission rule for such a path does not let its file tools read the source, so they ask '
    'before each read (seen with Claude Code 2.1.346). Move or rename the source so that its '
    'path has no \\( or \\), then build again.'
)


class AgentRefusedError(ValueError):
    """The builder cannot keep this CLI, or this build mode of it, inside its sandbox."""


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


def check_source(agent: str, source: str) -> None:
    """Refuse a Claude Code build from a local source that no Read rule lets it read alone.

    Raises:
        AgentRefusedError: With the reason.
    """
    if agent != 'claude' or urlsplit(source).scheme in {'http', 'https'}:
        return
    if '?' in source:
        raise AgentRefusedError(_UNNAMED_SOURCE)
    if '\\(' in source or '\\)' in source:
        raise AgentRefusedError(_ESCAPED_PAREN_SOURCE)
    parts = Path(source).parts
    # Claude Code trims a name as JavaScript does, and U+FEFF is the one character that trim
    # removes and str.isspace() does not count.
    if any(part[-1:].isspace() or part.endswith('\ufeff') for part in parts):
        raise AgentRefusedError(_SPACE_ENDED_SOURCE)
    if any(part.endswith('.') for part in parts):
        raise AgentRefusedError(_DOT_ENDED_SOURCE)


def sandbox_args(
    agent: AgentName,
    source: str,
    mode: str,
    history: Path | None,
    headless: bool,
    home: Path,
    unreadable: Sequence[Path],
) -> list[str]:
    """Allow workspace edits, source inspection and workspace-scoped QA requests.

    Claude Code gets the same sandbox in both build modes. Headless, it refuses a command
    these arguments do not allow. In a terminal it asks the person there, and a command they
    approve still runs in the sandbox. In both CLIs no command reads an *unreadable* path or
    the login copy of any build in its builds folder. *home* is the CLI's own home.
    """
    host = urlsplit(source).hostname  # None for a local source.
    if agent == 'codex':
        return _codex_args(host, home, unreadable)
    return _claude_args(source, host, mode, history, headless, home, unreadable)


def _codex_args(host: str | None, home: Path, unreadable: Sequence[Path]) -> list[str]:
    """A permission profile: the workspace is the only writable root, *host* the only peer,
    and no command reads an *unreadable* path or the login copy of any build in its builds
    folder."""
    # Codex's own model traffic is not sandboxed; its shell reaches only the source host.
    network: dict[str, object] = (
        {'enabled': True, 'mode': 'full', 'allow_local_binding': False, 'domains': {host: 'allow'}}
        if host
        else {'enabled': False}
    )
    # The CLI reads its login itself, outside the sandbox. Its commands read no *unreadable*
    # path, nor the login copy of any build in its builds folder, also one that starts later.
    # authoring_env points TMPDIR into the workspace, which leaves it the only writable root.
    others = f'{_in_glob(home.resolve().parent.parent)}/*/home/auth.json'
    filesystem = {':slash_tmp': 'read'} | dict.fromkeys([others, *_exact(unreadable)], 'deny')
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


def _path_or_glob(path: Path) -> str:
    """*path* as a Codex permission entry, the one place that decides its form. With none of
    * ? [ ] in it, it stays as it is, and Codex reads it as *path* and, for a folder, everything
    under it. Else it is a glob that matches *path* alone: see _in_glob."""
    return _in_glob(path) if _GLOB.search(str(path)) else str(path)


def _in_glob(path: Path) -> str:
    """*path* as part of a Codex glob: each character a glob reads in a special way becomes a
    class of that one character."""
    return _GLOB_CHARACTER.sub(r'[\1]', str(path))


def _exact(paths: Sequence[Path]) -> Iterator[str]:
    """Codex entries for *paths* and all below them, each one alone."""
    for path in paths:
        entry = _path_or_glob(path)
        yield entry
        # A glob, which for a folder matches the folder alone. Only then: on Linux, Codex
        # expands the deny globs before each command, and stops past 8192 matches of them all.
        if entry != str(path):
            yield f'{entry}/**'


def _source_rules(source: str, host: str | None) -> list[str]:
    """What Claude Code may do with the source unasked: read a local one, fetch a remote one."""
    if host is None:
        # The file tools ask before a read outside the workspace. Headless, that is a refusal.
        # Two leading slashes mark an absolute path in a rule.
        path = _PATTERN.sub(r'\\\1', source.replace('\\', '\\' * 4))
        return [f'Read(/{path}/**)' if Path(source).is_dir() else f'Read(/{path})']
    url = urlsplit(source)
    # Options end at `--`, so no --upload-pack, -c, --config or --output can follow.
    origin = f'{url.scheme}://{url.netloc}'
    return [
        f'Bash(git clone -- {origin}/*)',
        f'Bash(curl -fsSL --proto =http,https -- {origin}/*)',
        f'WebFetch(domain:{host})',
    ]


def _claude_args(
    source: str,
    host: str | None,
    mode: str,
    history: Path | None,
    headless: bool,
    home: Path,
    unreadable: Sequence[Path],
) -> list[str]:
    """The shell sandbox with no unsandboxed fallback, and the tool uses that need no prompt."""
    allow = [
        # authoring_env's scrub variable makes Claude Code ignore --permission-mode, so a
        # rule is what lets the file tools edit the workspace with nobody there to ask.
        'Edit(./**)',
        'Bash(deepgym new *)',
        f'Bash(deepgym qa envs/* --mode {mode})',
        f'Bash(deepgym qa envs/* --mode {mode} --mutants)',
        *allowed_git(history, remote=bool(host)),
        *_source_rules(source, host),
    ]
    settings = {
        'sandbox': {
            'enabled': True,
            'failIfUnavailable': True,
            'allowUnsandboxedCommands': False,
            'autoAllowBashIfSandboxed': False,
            # Strict: any other host is refused, and a person in a terminal is not asked.
            'network': {'allowedDomains': [host] if host else [], 'strictAllowlist': True},
            # A command a person approves in a terminal runs here too, and reads none of these.
            # Claude Code reads [ ] * ? in an entry as a pattern, which still denies the path;
            # escaped, an entry no longer denied it (seen with Claude Code 2.1.346).
            'filesystem': {
                'denyRead': [
                    f'{home.resolve().parent.parent}/*/home/auth.json',
                    *(str(path) for path in unreadable),
                ]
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
