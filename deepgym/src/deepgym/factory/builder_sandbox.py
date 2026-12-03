"""Name the CLIs that may author a gym and the sandbox arguments each one starts with.

The builder starts a CLI only in a sandbox the agent cannot widen: writes stay in the
workspace, its shell reaches the source host at most, and the commands it runs never get
the provider key. A CLI, or a build mode of one, that cannot be held to that is refused.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Literal, get_args
from urllib.parse import urlsplit

from deepgym.factory.builder_git import DENIED, allowed_git

AgentName = Literal['claude', 'codex']
_CODEX_PROFILE = 'deepgym_build'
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


def sandbox_args(
    agent: AgentName, source: str, mode: str, history: Path | None, headless: bool
) -> list[str]:
    """Allow workspace edits, source inspection and workspace-scoped QA requests.

    Claude Code gets the same sandbox in both build modes. Headless, it refuses a command
    these arguments do not allow. In a terminal it asks the person there, and a command they
    approve still runs in the sandbox.
    """
    host = urlsplit(source).hostname  # None for a local source.
    if agent == 'codex':
        return _codex_args(host)
    return _claude_args(source, host, mode, history, headless)


def _codex_args(host: str | None) -> list[str]:
    """A permission profile: the workspace is the only writable root, *host* the only peer."""
    # Codex's own model traffic is not sandboxed; its shell reaches only the source host.
    network = (
        f'{{enabled=true,mode="full",allow_local_binding=false,'
        f'domains={{{json.dumps(host)}="allow"}}}}'
        if host
        else '{enabled=false}'
    )
    return [
        'exec',
        '--json',
        '--skip-git-repo-check',
        # The user's own config and command rules could each widen the profile below.
        '--ignore-user-config',
        '--ignore-rules',
        '-c',
        f'default_permissions="{_CODEX_PROFILE}"',
        '-c',
        f'permissions.{_CODEX_PROFILE}.extends=":workspace"',
        # authoring_env points TMPDIR into the workspace, which leaves it the only
        # writable root.
        '-c',
        f'permissions.{_CODEX_PROFILE}.filesystem={{":slash_tmp"="read"}}',
        '-c',
        f'permissions.{_CODEX_PROFILE}.network={network}',
        '-c',
        'features.network_proxy=true',
        '-c',
        'shell_environment_policy.include_only=["PATH","HOME","TMPDIR","TEMP","TMP",'
        '"GIT_CEILING_DIRECTORIES","DEEPGYM_BUILD_CHANNEL","DEEPGYM_QA_DIR"]',
    ]


def _source_rules(source: str, host: str | None) -> list[str]:
    """What Claude Code may do with the source unasked: read a local one, fetch a remote one."""
    if host is None:
        # The file tools ask before a read outside the workspace. Headless, that is a refusal.
        # Two leading slashes mark an absolute path in a rule.
        return [f'Read(/{source}/**)' if Path(source).is_dir() else f'Read(/{source})']
    url = urlsplit(source)
    # Options end at `--`, so no --upload-pack, -c, --config or --output can follow.
    origin = f'{url.scheme}://{url.netloc}'
    return [
        f'Bash(git clone -- {origin}/*)',
        f'Bash(curl -fsSL --proto =http,https -- {origin}/*)',
        f'WebFetch(domain:{host})',
    ]


def _claude_args(
    source: str, host: str | None, mode: str, history: Path | None, headless: bool
) -> list[str]:
    """The shell sandbox with no unsandboxed fallback, and the tool uses that need no prompt."""
    permissions = [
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
        },
        'permissions': {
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
        '--allowedTools',
        *permissions,
    ]
    if not headless:
        return sandbox
    # Printing events is the only difference: with nobody there, Claude Code refuses
    # whatever these arguments do not allow.
    return ['--print', '--verbose', '--output-format', 'stream-json', *sandbox]
