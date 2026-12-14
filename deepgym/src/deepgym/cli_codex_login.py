"""Find what the host's own Codex calls its model with, for a host relay run (see
:mod:`deepgym.cli_host_login`, which holds what every host relay shares)."""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from pathlib import Path

from deepgym.cli_host_login import DUMMY, ENDPOINT, HostRelay, relay_for

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

# Settings of a Codex model provider: copied to the sandbox CLI as they are (they shape its
# requests and retries, and hold no credential), the ones the relay carries itself, and the
# ones the sandbox does without. The relay refuses a provider with any other setting.
_COPIED = frozenset(
    'wire_api capabilities request_max_retries stream_max_retries stream_idle_timeout_ms '
    'websocket_connect_timeout_ms supports_websockets supports_standalone_web_search'.split()
)
_CREDENTIALS = frozenset({'env_key', 'experimental_bearer_token', 'requires_openai_auth'})
_UNUSED = frozenset({'name', 'base_url', 'env_key_instructions'})
# The variable a sandbox copy of a provider with an env_key reads its dummy from: a name of
# the relay's, so the host's own variable names stay out of the sandbox and the trace.
_RELAY_KEY = 'DEEPGYM_RELAY_KEY'
_BARE_KEY = re.compile(r'[A-Za-z0-9_-]+')


def codex_login(
    *,
    api_key: str | None = None,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> HostRelay:
    """Read what the host's Codex calls its model with: the model provider its
    ``config.toml`` names (``model_provider``), with that provider's key, or for the built-in
    OpenAI provider ``CODEX_API_KEY``, ``OPENAI_API_KEY`` or the key in its ``auth.json``.
    *api_key*, when given, is the key in place of the host's. A provider or profile chosen on
    the host's command line (``-c``, ``--profile``) is not seen. The relay it returns reads the
    key again the same way after the model API refuses it.

    Raises:
        ValueError: If the host has no credential the relay can carry (its ChatGPT login
            included), its config has the legacy top-level ``profile`` key, or its provider
            has settings the relay cannot carry or another API than Responses, or a base URL
            or certificate file it names cannot be used (see
            :func:`~deepgym.cli_host_login.relay_for`).
    """
    found = _codex_login(api_key, os.environ if environ is None else environ, home)
    return replace(found, reread=partial(codex_login, api_key=api_key, environ=environ, home=home))


def codex_home(environ: Mapping[str, str], home: Path | None = None) -> Path:
    """The folder the host's Codex keeps its config and login in: ``CODEX_HOME``, else
    ``.codex`` in *home*, the user's home by default."""
    return Path(environ.get('CODEX_HOME') or (home or Path.home()) / '.codex')


def _codex_login(api_key: str | None, environ: Mapping[str, str], home: Path | None) -> HostRelay:
    folder = codex_home(environ, home)
    path = folder / 'config.toml'
    config = tomllib.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    if 'profile' in config:  # Codex 0.172 refuses it too: never guess which provider it meant
        raise ValueError(
            f'{path} names a profile with the legacy top-level profile key, which Codex no '
            'longer reads: remove it so the relay calls the provider the host Codex uses'
        )
    api_key = (api_key or '').strip()  # as an .env line leaves it
    provider = config.get('model_provider', 'openai')
    if provider == 'openai':
        upstream = config.get('openai_base_url') or 'https://api.openai.com/v1'
        key = api_key or openai_key(environ, folder)
        args = ('--config', f'openai_base_url={_toml(ENDPOINT)}')
        headers = {'authorization': f'Bearer {key}'}
        return relay_for('openai', environ, upstream, headers, {'CODEX_API_KEY': DUMMY}, args, None)
    table = (config.get('model_providers') or {}).get(provider)
    if not isinstance(table, dict) or not table.get('base_url'):
        raise ValueError(f'The host Codex provider {provider!r} has no base_url in {path}')
    unknown = set(table) - _COPIED - _CREDENTIALS - _UNUSED
    if unknown:
        raise ValueError(f'The host relay cannot carry these provider settings: {sorted(unknown)}')
    if table.get('wire_api', 'responses') != 'responses':
        raise ValueError('The host relay serves the Responses API only (wire_api = "responses")')
    sandbox = {name: value for name, value in table.items() if name in _COPIED}
    headers, env = {}, {}
    if name := table.get('env_key'):
        key = api_key or environ.get(name, '').strip()
        if not key:
            raise ValueError(f'{name}, the host Codex provider key, is not set')
        headers['authorization'], env[_RELAY_KEY], sandbox['env_key'] = (
            f'Bearer {key}',
            DUMMY,
            _RELAY_KEY,
        )
    elif token := table.get('experimental_bearer_token'):
        headers['authorization'] = f'Bearer {api_key or token}'
        sandbox['experimental_bearer_token'] = DUMMY
    elif table.get('requires_openai_auth'):
        key = api_key or openai_key(environ, folder)
        headers['authorization'], env['CODEX_API_KEY'] = f'Bearer {key}', DUMMY
        sandbox['requires_openai_auth'] = True
    elif api_key:
        raise ValueError(f'The host Codex provider {provider!r} takes no key: leave api_key unset')
    sandbox |= {'name': 'DeepGym host relay', 'base_url': ENDPOINT}
    args = (
        '--config',
        'model_provider="deepgym_relay"',
        '--config',
        f'model_providers.deepgym_relay={_toml(sandbox)}',
    )
    billing = None if headers else 'The host Codex provider signs its calls itself: USD unknown'
    return relay_for('openai', environ, table['base_url'], headers, env, args, billing)


def openai_key(environ: Mapping[str, str], codex_home: Path) -> str:
    """The host Codex's OpenAI API key: from its environment, else its ``auth.json``."""
    path = codex_home / 'auth.json'
    auth = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    for key in (
        environ.get('CODEX_API_KEY'),
        environ.get('OPENAI_API_KEY'),
        auth.get('OPENAI_API_KEY'),
    ):
        if isinstance(key, str) and key.strip():
            return key.strip()
    if auth.get('tokens'):
        raise ValueError(
            "The host's Codex signs in with its ChatGPT login, which the host relay cannot carry: "
            'in that mode the CLI also calls ChatGPT account endpoints, which the relay refuses. '
            'Give the host an OpenAI API key, or a model provider of its own in config.toml'
        )
    raise ValueError('No Codex credential on the host: set CODEX_API_KEY or OPENAI_API_KEY')


def _toml(value: object) -> str:
    """Write *value* as TOML, for a Codex ``--config`` option."""
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return f'[{", ".join(map(_toml, value))}]'
    if isinstance(value, dict):
        items = (
            f'{key if _BARE_KEY.fullmatch(key) else _toml(key)} = {_toml(item)}'
            for key, item in value.items()
        )
        return f'{{{", ".join(items)}}}'
    raise ValueError(f'Cannot pass a {type(value).__name__} setting to Codex')
