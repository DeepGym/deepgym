"""Find what the host's own Codex calls its model with, for a host relay run or a build (see
:mod:`deepgym.cli_host_login`, which holds what every host relay shares)."""

from __future__ import annotations

import base64
import json
import math
import os
import re
import sys
import time
from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

from deepgym._cli_worker import toml_string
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
# What a build's copy of a ChatGPT login keeps of the host's auth.json: these fields, these
# tokens and an empty refresh token.
_KEPT_FIELDS = ('auth_mode', 'last_refresh')
_KEPT_TOKENS = ('id_token', 'access_token', 'account_id')
# Only an exp in milliseconds lands more than a century ahead, so such an exp cannot be read.
_CENTURY = 100 * 365.25 * 24 * 3600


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


def codex_metrics_off() -> list[str]:
    """The options that keep another Codex from sending OpenAI the metrics that the host's own
    doesn't send, as its ``config.toml`` says."""
    try:
        config = _config(codex_home(os.environ) / 'config.toml')
    except (OSError, ValueError):  # Codex may read one that Python can't. Then none are sent.
        config = {'analytics': {'enabled': False}}
    match config:
        case {'analytics': {'enabled': False}}:  # The metrics and all else that Codex reports.
            return ['-c', 'analytics.enabled=false']
        # None at all, or to a collector of the user's own, whose address stays with them.
        case {'otel': {'metrics_exporter': exporter}} if exporter != 'statsig':
            return ['-c', 'otel.metrics_exporter="none"']
    return []


def _config(path: Path) -> dict[str, Any]:
    """The settings in the ``config.toml`` at *path*, or none."""
    return tomllib.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}


def _codex_login(api_key: str | None, environ: Mapping[str, str], home: Path | None) -> HostRelay:
    folder = codex_home(environ, home)
    path = folder / 'config.toml'
    config = _config(path)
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
        args = ('--config', f'openai_base_url={toml_value(ENDPOINT)}')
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
        f'model_providers.deepgym_relay={toml_value(sandbox)}',
    )
    billing = None if headers else 'The host Codex provider signs its calls itself: USD unknown'
    return relay_for('openai', environ, table['base_url'], headers, env, args, billing)


def chatgpt_login(codex_home: Path) -> tuple[str, frozenset[str]]:
    """The host Codex's ChatGPT login as ``auth.json`` text for another Codex home, and every
    value of it a trace must not show.

    The copy holds the login's mode, tokens, account id and last renewal, and nothing else of
    the host's file. It has no refresh token. Codex renews the login with it and each one
    works once, so a second Codex that renewed it would sign the host's Codex out. The copy
    works until its access token expires.

    Raises:
        ValueError: If the host's Codex has no ChatGPT login, or its access token expired or
            has no expiry that can be read.
    """
    auth = _auth(codex_home)
    tokens = auth.get('tokens')
    access = tokens.get('access_token') if isinstance(tokens, dict) else None
    if not isinstance(tokens, dict) or not isinstance(access, str) or not access:
        raise ValueError(
            'No Codex credential on the host: set CODEX_API_KEY or OPENAI_API_KEY, '
            'or run `codex login`'
        )
    if auth.get('auth_mode') not in (None, 'chatgpt'):
        raise ValueError(
            "Codex's saved login on this machine is not a ChatGPT login: run `codex login`, or "
            'set OPENAI_API_KEY for builds'
        )
    expires = _expiry(access)
    if expires is None:
        raise ValueError(
            'Your Codex ChatGPT login cannot be read: run `codex login`, or set OPENAI_API_KEY '
            'for builds'
        )
    if expires <= time.time():
        raise ValueError(
            "Codex's saved ChatGPT login on this machine has expired: run `codex login`, or set "
            'OPENAI_API_KEY for builds'
        )
    kept = {name: tokens[name] for name in _KEPT_TOKENS if isinstance(tokens.get(name), str)}
    copy = {name: auth[name] for name in _KEPT_FIELDS if isinstance(auth.get(name), str)}
    copy['tokens'] = {**kept, 'refresh_token': ''}
    # A trace hides every value of the copy, the email in its id_token and the host's refresh
    # token, which the copy leaves out, but not the mode: hiding the word chatgpt would cut it
    # from every trace and source that holds it.
    email = _claims(kept.get('id_token', '')).get('email')
    held = [*kept.values(), copy.get('last_refresh'), email, tokens.get('refresh_token')]
    return json.dumps(copy), frozenset(value for value in held if isinstance(value, str) and value)


def _expiry(token: str) -> float | None:
    """When the JWT *token* expires, in seconds since the epoch: its ``exp`` claim when that is
    a finite number and not a bool, else None."""
    expires = _claims(token).get('exp')
    if isinstance(expires, bool) or not isinstance(expires, int | float):
        return None
    try:
        seconds = float(expires)
    except OverflowError:  # An int too large for a float.
        return None
    return seconds if math.isfinite(seconds) and seconds < time.time() + _CENTURY else None


def _claims(token: str) -> dict[str, object]:
    """The claims of the JWT *token*, or none when its payload is not a JSON object in UTF-8."""
    try:
        payload = token.split('.')[1]
        text = base64.urlsafe_b64decode(payload + '=' * (-len(payload) % 4)).decode('utf-8')
        claims = json.loads(text)
    except (IndexError, ValueError, RecursionError):  # binascii and Unicode errors are ValueErrors
        return {}
    return claims if isinstance(claims, dict) else {}


def _auth(codex_home: Path) -> dict[str, object]:
    """The host Codex's ``auth.json``: an API key or a ChatGPT login, or empty."""
    path = codex_home / 'auth.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}


def openai_key(environ: Mapping[str, str], codex_home: Path) -> str:
    """The host Codex's OpenAI API key: from its environment, else its ``auth.json``."""
    auth = _auth(codex_home)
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


def toml_value(value: object) -> str:
    """Write *value* as TOML, for a Codex ``--config`` option."""
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        return toml_string(value)
    if isinstance(value, list):
        return f'[{", ".join(map(toml_value, value))}]'
    if isinstance(value, dict):
        items = (
            f'{key if _BARE_KEY.fullmatch(key) else toml_value(key)} = {toml_value(item)}'
            for key, item in value.items()
        )
        return f'{{{", ".join(items)}}}'
    raise ValueError(f'Cannot pass a {type(value).__name__} setting to Codex')
