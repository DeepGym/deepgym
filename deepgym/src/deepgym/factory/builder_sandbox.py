"""Name the CLIs that may author a gym and the sandbox arguments each one starts with.

The builder starts a CLI only in a sandbox the agent cannot widen: writes stay in the
workspace, its shell reaches the source host at most, and the commands it runs never get
the provider key. A CLI, or a build mode of one, that cannot be held to that is refused.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Literal, get_args
from urllib.parse import urlsplit

from deepgym.factory.builder_codex import codex_args
from deepgym.factory.builder_git import DENIED, allowed_git
from deepgym.factory.builder_github import pages_only
from deepgym.factory.builder_rules import closed_rules, package_rule, rule_alone
from deepgym.factory.builder_source import AgentRefusedError
from deepgym.factory.builder_source import check_source as check_source
from deepgym.factory.builder_system import system_paths
from deepgym.factory.builder_temp import shared_claude_temp
from deepgym.folder_links import as_stored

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
    headless: bool,
    home: Path,
    readable: Sequence[Path],
    unreadable: Sequence[Path],
    *,
    workspace: Path,
) -> list[str]:
    """Allow workspace edits, source inspection and workspace-scoped QA requests.

    Claude Code gets the same sandbox in both build modes, and runs any command there without
    asking. Headless with a source at an address, it refuses one that :func:`_listed_commands`
    does not name. In both CLIs a command reads only the system's folders and the *readable*
    paths, and in those no *unreadable* path nor the login copy of any build in its builds
    folder. *home* is the CLI's own home.
    """
    if agent == 'codex':
        return codex_args(source, home, readable, unreadable)
    host = urlsplit(source).hostname  # None for a local source.
    return _claude_args(
        source, host, mode, headless, home, readable, unreadable, workspace=workspace
    )


def source_origin(source: str) -> str:
    """The origin of an HTTP(S) *source*: the scheme in lowercase, and the host and port as
    written there. Claude Code's rules match that text, case and all."""
    url = urlsplit(source)
    return f'{url.scheme}://{url.netloc}'


def _listed_commands(source: str, mode: str) -> list[str]:
    """The commands that a headless Claude Code runs with a *source* at an address: DeepGym's own,
    git in a clone, and what fetches. Options end at `--`, so no --upload-pack, -c, --config or
    --output can follow."""
    origin = source_origin(source)
    return [
        'Bash(deepgym --help)',
        'Bash(deepgym qa --help)',
        'Bash(deepgym run --help)',
        'Bash(deepgym new *)',
        f'Bash(deepgym qa envs/* --mode {mode})',
        f'Bash(deepgym qa envs/* --mode {mode} --mutants)',
        'Bash(deepgym run envs/* --solution *)',
        *allowed_git(),
        f'Bash(git clone -- {origin}/*)',
        f'Bash({CURL} -- {origin}/*)',
    ]


def _source_rules(source: str, host: str | None) -> list[str]:
    """What the tools of Claude Code may do with the source unasked: read a local one that a rule
    can name alone, fetch a remote one."""
    if host is None:
        # The file tools ask before a read outside the workspace. Headless, that is a refusal.
        return rule_alone('Read', Path(source))
    return [f'WebFetch(domain:{name})' for name in (host, *pages_only(source))]


def _claude_args(
    source: str,
    host: str | None,
    mode: str,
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
        *rule_alone('Edit', workspace),
        # The sandbox below holds every command, so none asks. Headless with a source at an address,
        # where no person sees a command, only those of a list run.
        *(_listed_commands(source, mode) if headless and host else ['Bash', *package_rule()]),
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
    allow = ['Edit(./**)', *rule_alone('Edit', workspace), 'Bash']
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
    builds = as_stored(home.resolve()).parent.parent
    opened, closed = [*map(as_stored, readable)], [*map(as_stored, unreadable)]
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
            # paths, and in those none of the paths denied after /: Claude Code finds those by the
            # letters of the two paths, so each is as_stored. An allowed entry wins over
            # a denied folder that holds it, and a denied entry inside an allowed folder stays
            # denied. Claude Code reads [ ] * ? in an entry as a pattern, which still denies
            # the path; escaped, an entry no longer denied it (seen with Claude Code 2.1.346).
            # It writes in the workspace and in the temporary folder of its own.
            'filesystem': {
                'denyRead': [
                    '/',
                    f'{builds}/*/home/auth.json',
                    *(str(path) for path in closed),
                ],
                'allowRead': [*system_paths(), *(str(path) for path in opened)],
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
            'deny': [
                *(f'Bash(git *{denied}*)' for denied in DENIED),
                *closed_rules(builds, opened, closed),
            ],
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
