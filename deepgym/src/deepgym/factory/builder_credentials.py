"""Limit the authoring CLI environment and keep its credentials out of console traces."""

import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal
from urllib.parse import unquote, unquote_plus, urlsplit

from deepgym.factory.builder_git import ENV as GIT_ENV
from deepgym.qa.report import QA_DIR_ENV
from deepgym.redaction import Scrub, redactor

_RUNTIME = (
    'HOME',
    'PATH',
    'SHELL',
    'TMPDIR',
    'TMP',
    'TEMP',
    'TERM',
    'COLORTERM',
    'LANG',
    'LC_ALL',
    'LC_CTYPE',
    'XDG_CONFIG_HOME',
    'XDG_DATA_HOME',
    'USERPROFILE',
    'APPDATA',
    'LOCALAPPDATA',
    'SYSTEMROOT',
    'COMSPEC',
    'PATHEXT',
)
_KEYS = ('ANTHROPIC_API_KEY', 'CODEX_API_KEY', 'OPENAI_API_KEY')
TMP_DIR = '.tmp'
"""The folder at the top of a Codex build's workspace that holds its temporary files."""


def authoring_env(agent: Literal['claude', 'codex'], workspace: Path) -> dict[str, str]:
    """Keep runtime and login settings plus at most the selected provider's key.

    Claude Code keeps the key for its own API calls and strips it from its Bash, hook and
    MCP subprocesses; its git ignores system and global config. Codex filters its shell
    environment in its own arguments; its temporary directory is the workspace's ``.tmp``,
    the only writable root it gets. Neither CLI's git looks above the workspace, so a
    workspace inside the source's repository never reads that repository's config.
    """
    config = 'CLAUDE_CONFIG_DIR' if agent == 'claude' else 'CODEX_HOME'
    child = {name: os.environ[name] for name in (*_RUNTIME, config) if name in os.environ}
    keys = ('ANTHROPIC_API_KEY',) if agent == 'claude' else ('CODEX_API_KEY', 'OPENAI_API_KEY')
    for key in keys:
        if value := os.environ.get(key):
            child[keys[0]] = value
            break
    if agent == 'claude':
        child['CLAUDE_CODE_SUBPROCESS_ENV_SCRUB'] = '1'
        child.update(GIT_ENV)
    else:
        tmp = workspace / TMP_DIR
        tmp.mkdir(mode=0o700, exist_ok=True)
        child.update(dict.fromkeys(('TMPDIR', 'TMP', 'TEMP'), str(tmp)))
    child['GIT_CEILING_DIRECTORIES'] = str(workspace.parent)
    child[QA_DIR_ENV] = str(workspace / 'qa')
    return child


def trace_scrubber(source: str, child: dict[str, str]) -> Scrub:
    """Hide the provider key, the source's query and fragment, and secret-looking values."""
    secrets = {child[key] for key in _KEYS if key in child}
    url = urlsplit(source)
    clean = source
    if url.scheme in {'http', 'https'}:
        clean = url._replace(query='', fragment='').geturl()
        for part in (url.query, url.fragment):
            for field in part.split('&'):
                value = field.partition('=')[2] if '=' in field else field
                if value:
                    secrets.update((value, unquote_plus(value), unquote(value)))
    redact = redactor(secrets)

    def scrub(texts: Sequence[str], groups: Iterable[Sequence[int]] = ()) -> list[str]:
        if clean != source:
            texts = [t.replace(repr(source), repr(clean)).replace(source, clean) for t in texts]
        return redact(texts, groups)

    return scrub
