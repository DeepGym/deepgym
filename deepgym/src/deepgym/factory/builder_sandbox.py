"""Name the CLIs that may author a gym and the sandbox arguments each one starts with.

The builder starts a CLI only in a sandbox the agent cannot widen: writes stay in the
workspace, its shell reaches the source host at most, and the commands it runs never get
the provider key. A CLI, or a build mode of one, that cannot be held to that is refused.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Literal, get_args
from urllib.parse import urlsplit

from deepgym.factory.builder_codex import codex_args
from deepgym.factory.builder_git import DENIED, allowed_git
from deepgym.factory.builder_github import pages_only
from deepgym.factory.builder_source import AgentRefusedError
from deepgym.factory.builder_source import check_source as check_source
from deepgym.factory.builder_system import system_paths
from deepgym.factory.builder_temp import shared_claude_temp

AgentName = Literal['claude', 'codex']
# The fetch the builder names and allows: http and https only. Claude Code refuses a word that
# starts with =, as in --proto =http,https, as zsh equals expansion in any shell (seen with
# Claude Code 2.1.346).
CURL = 'curl -fsSL --proto -all,http,https'
KEYS = (
    'ANTHROPIC_API_KEY',
    'ANTHROPIC_AUTH_TOKEN',
    'ANTHROPIC_CUSTOM_HEADERS',
    'CLAUDE_CODE_OAUTH_TOKEN',
)
"""The variables that can hold Claude Code's login."""
HIDDEN = (
    *KEYS,
    'GOOGLE_APPLICATION_CREDENTIALS',
    # A gateway's address can hold a password.
    'ANTHROPIC_BASE_URL',
    'ANTHROPIC_VERTEX_BASE_URL',
    # The token of the session's own message socket, which Claude Code adds itself.
    'CLAUDE_CODE_MESSAGING_TOKEN',
    # The CLI's own folder, and the Git config of its own calls (see builder_git.write_config).
    'CLAUDE_CONFIG_DIR',
    'GIT_CONFIG_GLOBAL',
)
"""The variables of Claude Code's own environment that no command of a build starts with."""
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
_HEADLESS = ('--print', '--verbose', '--output-format', 'stream-json')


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
    *,
    workspace: Path,
) -> list[str]:
    """Allow workspace edits, source inspection and workspace-scoped QA requests.

    Claude Code gets the same sandbox in both build modes. In a terminal it runs any command
    there without asking. Headless, it refuses one that :func:`_listed_commands` does not name.
    In both CLIs a command reads only the system's folders and the *readable* paths, and in
    those no *unreadable* path nor the login copy of any build in its builds folder. *home* is
    the CLI's own home.
    """
    host = urlsplit(source).hostname  # None for a local source.
    if agent == 'codex':
        return codex_args(host, home, readable, unreadable)
    return _claude_args(
        source, host, mode, history, headless, home, readable, unreadable, workspace=workspace
    )


def source_origin(source: str) -> str:
    """The origin of an HTTP(S) *source*: the scheme in lowercase, and the host and port as
    written there. Claude Code's rules match that text, case and all."""
    url = urlsplit(source)
    return f'{url.scheme}://{url.netloc}'


def _path_rule(tool: Literal['Read', 'Edit'], path: str) -> str:
    """The rule that lets the file tools read or edit the file or folder *path* unasked. Two
    leading slashes mark an absolute path."""
    named = _PATTERN.sub(r'\\\1', path.replace('\\', '\\' * 4))
    return f'{tool}(/{named}/**)' if Path(path).is_dir() else f'{tool}(/{named})'


def _rule_alone(tool: Literal['Read', 'Edit'], folder: Path) -> list[str]:
    """The rule for *folder*, or none for a folder no rule can name alone: with a ? in its path the
    file tools would read a folder beside it too, for what they may edit they may read."""
    try:
        check_source('claude', str(folder))
    except AgentRefusedError:
        return []
    return [] if _has_twin(folder) else [_path_rule(tool, str(folder))]


def _has_twin(folder: Path) -> bool:
    """Whether, as the build starts, a name in the path of *folder* stands beside one that differs
    from it in letter case only, as Gym beside gym can on Linux. A rule for either names both (seen
    with Claude Code 2.1.358)."""
    return any(
        sum(beside.name.casefold() == path.name.casefold() for beside in path.parent.glob('*')) > 1
        for path in (folder, *folder.parents)
    )


def _package_rule() -> list[str]:
    """Let the file tools read the folder that holds the ``deepgym`` package, which every command
    reads already (see :func:`~deepgym.factory.builder_reads.readable_paths`): an agent searches
    there for a module by its name."""
    return _rule_alone('Read', Path(__file__).resolve().parents[2])


def _listed_commands(mode: str) -> list[str]:
    """The commands of DeepGym's own a headless Claude Code runs. None for mkdir, rm, mv or cp:
    with a rule, Claude Code let them write outside the workspace, in a temporary folder every
    session shares (seen with Claude Code 2.1.346)."""
    return [
        'Bash(deepgym --help)',
        'Bash(deepgym qa --help)',
        'Bash(deepgym new *)',
        f'Bash(deepgym qa envs/* --mode {mode})',
        f'Bash(deepgym qa envs/* --mode {mode} --mutants)',
    ]


def _source_rules(source: str, host: str | None) -> list[str]:
    """What Claude Code may do with the source unasked: read a local one, fetch a remote one."""
    if host is None:
        # The file tools ask before a read outside the workspace. Headless, that is a refusal.
        return [_path_rule('Read', source)]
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
    *,
    workspace: Path,
) -> list[str]:
    """The shell sandbox with no way out of it, and the tool uses that need no prompt."""
    allow = [
        # The file tools edit the workspace with nobody there to ask. In a rule, ./ is the folder
        # that the shell stands in, so after a cd only the second one holds (seen with Claude Code
        # 2.1.358). The first is for a workspace that no rule can name alone.
        'Edit(./**)',
        *_rule_alone('Edit', workspace),
        # The sandbox below holds every command. In a terminal a person sees each one, so none
        # asks. Headless nobody does, and a list of commands is a second lock.
        *(_listed_commands(mode) if headless else ['Bash', *_package_rule()]),
        *(allowed_git(history, remote=bool(host)) if headless else []),
        *_source_rules(source, host),
    ]
    tools = 'Bash,Read,Write,Edit,Glob,Grep,WebFetch'
    # Strict: any other host is refused, and a person in a terminal is not asked.
    network: dict[str, object] = {'allowedDomains': [host] if host else [], 'strictAllowlist': True}
    if pages := pages_only(source):
        # Claude Code adds each WebFetch host to the shell's allowlist. Denied there, a host is
        # out of the shell's reach and WebFetch still reads it (seen with Claude Code 2.1.346).
        network['deniedDomains'] = pages
    lock = _claude_lock(tools, allow, network, home, readable, unreadable)
    # With nobody there, Claude Code refuses whatever these arguments do not allow.
    return [*_HEADLESS, *lock] if headless else lock


def closed_claude_args(
    workspace: Path, home: Path, readable: Sequence[Path], unreadable: Sequence[Path]
) -> list[str]:
    """The arguments of a headless Claude Code that works in *workspace* alone: it runs any command
    there, reads the *readable* paths besides, without the *unreadable* ones in them, and has no
    network. *home* is its own."""
    allow = ['Edit(./**)', *_rule_alone('Edit', workspace), 'Bash']
    network = {'allowedDomains': [], 'strictAllowlist': True}
    tools = 'Bash,Read,Write,Edit,Glob,Grep'
    return [*_HEADLESS, *_claude_lock(tools, allow, network, home, readable, unreadable)]


def _claude_lock(
    tools: str,
    allow: Sequence[str],
    network: Mapping[str, object],
    home: Path,
    readable: Sequence[Path],
    unreadable: Sequence[Path],
) -> list[str]:
    """The settings that hold Claude Code to its *tools*, to what the rules in *allow* let them do
    unasked, and its commands to the *network* and to what they may read."""
    settings = {
        'sandbox': {
            'enabled': True,
            'failIfUnavailable': True,
            # The model can ask to run a command outside the sandbox. Claude Code then runs it
            # inside all the same, and asks nobody (seen with Claude Code 2.1.358).
            'allowUnsandboxedCommands': False,
            # The rules above say which command runs unasked, and nothing else.
            'autoAllowBashIfSandboxed': False,
            # The CLI's environment holds its login. No command starts with it.
            'credentials': {'envVars': [{'name': name, 'mode': 'deny'} for name in HIDDEN]},
            'network': network,
            # A command reads nothing at first, then the system's folders and the *readable*
            # paths, and in those none of the paths denied after /. An allowed entry wins over
            # a denied folder that holds it, and a denied entry inside an allowed folder stays
            # denied. Claude Code reads [ ] * ? in an entry as a pattern, which still denies
            # the path; escaped, an entry no longer denied it (seen with Claude Code 2.1.346).
            # It writes in the workspace and in the temporary folder of its own.
            'filesystem': {
                'denyRead': [
                    '/',
                    f'{home.resolve().parent.parent}/*/home/auth.json',
                    *(str(path) for path in unreadable),
                ],
                'allowRead': [*system_paths(), *(str(path) for path in readable)],
                'denyWrite': shared_claude_temp(),
            },
        },
        # No handler for claude-cli:// links that leads into the build's folder.
        'disableDeepLinkRegistration': 'disable',
        'permissions': {
            # The rules below decide, and what they leave open a person does. In a terminal Claude
            # Code starts in auto mode since 2.1.283, unless a setting says otherwise: a model then
            # judges each command in place of the rule Bash and may refuse it, and the file tools
            # read outside the workspace unasked. The second key keeps Shift+Tab from it too.
            'defaultMode': 'default',
            'disableAutoMode': 'disable',
            # Each rule is one string here. Claude Code cut an --allowedTools value at a space or
            # comma after a ): the rule for a source `a (1) b` let the file tools read `a (1`,
            # not the source (seen with Claude Code 2.1.346).
            'allow': list(allow),
            'deny': [f'Bash(git *{denied}*)' for denied in DENIED],
            # The file tools are outside the shell sandbox. This keeps their writes in the
            # workspace too, whoever approves them.
            'blockWritesOutsideWorkingDirectories': True,
        },
    }
    return [
        '--setting-sources',
        '',
        '--strict-mcp-config',
        '--tools',
        tools,
        '--settings',
        json.dumps(settings),
    ]
