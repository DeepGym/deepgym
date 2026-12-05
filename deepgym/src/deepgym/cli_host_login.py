"""Find what the host's own Claude Code calls its model with, for a host relay run, and what
every host relay shares: :class:`HostRelay`, the dummy credential, the host's network settings.

A CLI agent with ``host_relay=True`` keeps its model credential on the host (see
:mod:`deepgym.cli_relay`). When the run starts, :func:`claude_login` here, or
:func:`deepgym.cli_codex_login.codex_login`, reads the endpoint, the credential and the proxy
settings the host's own CLI would use. None of it enters the sandbox: the sandbox CLI gets a
dummy of the same kind, so it starts and words its requests as the host's CLI would, and calls
:data:`ENDPOINT`, which keeps even the path of the host's base URL on the host.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import ssl
import subprocess
import sys
import time
import unicodedata
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import httpx

from deepgym._cli_relay_worker import RELAY_PORT
from deepgym.redaction import MIN_STREAM

DUMMY = 'deepgym-host-relay'
"""What the sandbox CLI gets in place of each credential: enough to start, worth nothing."""

ENDPOINT = f'http://127.0.0.1:{RELAY_PORT}'
"""The sandbox CLI's base URL. The sandbox fills in the port its endpoint bound; the host adds
the path of its own base URL to each request it forwards."""

_API_PATHS = {
    'anthropic': ('/v1/messages', '/v1/messages/count_tokens'),
    'openai': ('/responses', '/responses/compact'),
}
# The largest request each model API documents (read 2026-12-05): 128 MB for Anthropic's
# Messages and Token Counting (platform.claude.com/docs/en/api/overview, "Request size
# limits"), and 512 MB total payload per request for OpenAI's Responses API
# (developers.openai.com/api/docs/guides/images-vision, "Request size"). Read as MiB, the
# larger reading, so the relay never refuses a request the API would take.
_REQUEST_LIMITS = {'anthropic': 128 * 1024 * 1024, 'openai': 512 * 1024 * 1024}
_HEADER_VALUE = re.compile(r'[\x21-\x7e]([\x20-\x7e]*[\x21-\x7e])?')
# The keychain account Claude Code 2.1.337 files its login under: $USER, else the account's
# name, when it is made of these characters; else its own fixed name.
_KEYCHAIN_ACCOUNT = re.compile(r'[a-zA-Z0-9._-]+')


@dataclass(frozen=True)
class HostRelay:
    """Where the host's CLI sends its model calls, what it signs them with, and what the
    sandbox CLI gets instead."""

    provider: Literal['anthropic', 'openai']
    upstream: str
    """The host CLI's base URL, with no trailing slash: each request's path is added to it."""
    headers: Mapping[str, str] = field(repr=False)
    """Auth headers by lower-case name, with the host's values: each replaces the dummy's."""
    env: Mapping[str, str]
    """What the sandbox CLI's environment gets: dummy credentials, and Claude Code's endpoint."""
    args: tuple[str, ...]
    """Options for the sandbox CLI's command line: Codex's endpoint and provider."""
    billing: str | None
    """Why the run's USD cost is unknown (a login); None for a credential billed per token."""
    proxy: str | None = field(default=None, repr=False)
    """The proxy the host's CLI would reach *upstream* through."""
    trust: tuple[str, ...] = ()
    """Certificate files the host adds for a TLS proxy, trusted next to the public ones."""
    expires: float | None = None
    """When the credential expires, in seconds since the epoch: a stored login's; else None."""
    reread: Callable[[], HostRelay] | None = field(default=None, repr=False, compare=False)
    """Find the host's credential again, as it was found for this relay: the relay calls it
    once the credential expires, or after the model API refuses it."""

    @property
    def paths(self) -> tuple[str, ...]:
        """The request paths (no query) the relay forwards; it refuses every other."""
        return _API_PATHS[self.provider]

    @property
    def limit(self) -> int:
        """The largest request body the model API documents; a larger one is refused (413)."""
        return _REQUEST_LIMITS[self.provider]

    @property
    def secrets(self) -> tuple[str, ...]:
        """The host's credentials, redacted wherever a run's output shows. One shorter than
        redaction reads in a stream (a local server's placeholder token, say) also turns up in
        ordinary text, where hiding it would mangle the agent's replies; it never enters the
        sandbox."""
        values = (value.removeprefix('Bearer ') for value in self.headers.values())
        return tuple(value for value in values if len(value) >= MIN_STREAM)


def relay_for(
    provider: Literal['anthropic', 'openai'],
    env: Mapping[str, str],
    upstream: str,
    headers: dict[str, str],
    sandbox: dict[str, str],
    args: tuple[str, ...],
    billing: str | None,
) -> HostRelay:
    """Return the relay a finder found, with the network settings of *env*, the environment
    the host's CLI runs in: the proxy it would reach *upstream* through, and the certificate
    files it adds for a TLS proxy (Claude Code: ``SSL_CERT_FILE`` and ``NODE_EXTRA_CA_CERTS``;
    Codex: ``CODEX_CA_CERTIFICATE``, else ``SSL_CERT_FILE``).

    Raises:
        ValueError: If *upstream* is no plain http(s) URL, a credential is no valid header
            value, or a certificate file cannot be read.
    """
    parts = urlsplit(upstream)
    plain = parts.username is None and parts.password is None and not parts.query
    if parts.scheme not in ('http', 'https') or not parts.hostname or not plain or parts.fragment:
        # Not quoted: a URL like that can hold a credential.
        raise ValueError(
            'The host CLI base URL must be a plain http(s) URL, with no user, password or '
            'query, for the relay to carry it'
        )
    # Printable, and no space at either end: else the HTTP client refuses the header, and
    # its error would quote the credential.
    if not all(_HEADER_VALUE.fullmatch(value) for value in headers.values()):
        raise ValueError('A host credential has characters an HTTP header cannot carry')

    def variable(name: str) -> str:  # lower case first, as curl and Python take them
        return env.get(name) or env.get(name.upper()) or ''

    proxy = None
    bypass = variable('no_proxy')
    if not (bypass and urllib.request.proxy_bypass_environment(parts.hostname, {'no': bypass})):
        proxy = variable(f'{parts.scheme}_proxy') or variable('all_proxy') or None
    if provider == 'openai':
        trust = tuple(filter(None, [env.get('CODEX_CA_CERTIFICATE') or env.get('SSL_CERT_FILE')]))
    else:
        trust = tuple(
            env[name] for name in ('SSL_CERT_FILE', 'NODE_EXTRA_CA_CERTS') if env.get(name)
        )
    trusted_context(trust)  # a certificate file that cannot be read fails here, not mid-run
    return HostRelay(provider, upstream.rstrip('/'), headers, sandbox, args, billing, proxy, trust)


def trusted_context(files: tuple[str, ...]) -> ssl.SSLContext:
    """Trust the public certificate authorities and the ones in *files*.

    Raises:
        ValueError: If a file holds no certificate that can be read.
    """
    context = httpx.create_ssl_context(trust_env=False)  # the public ones, as httpx trusts them
    for name in files:
        try:
            context.load_verify_locations(cafile=name)
        except OSError as exc:  # ssl.SSLError is one too
            raise ValueError('A certificate file the host names cannot be read') from exc
    return context


def claude_login(
    *,
    api_key: str | None = None,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> HostRelay:
    """Read what the host's Claude Code calls its model with.

    Its environment, with the ``env`` of its user settings over it, as Claude Code applies
    them. The credential is ``ANTHROPIC_AUTH_TOKEN`` and ``ANTHROPIC_API_KEY`` (both when both
    are set, as Claude Code sends both), else ``CLAUDE_CODE_OAUTH_TOKEN``, else its stored
    login; the base URL is ``ANTHROPIC_BASE_URL``. *api_key*, when given, is the key in place
    of the host's. The relay it returns reads the credential again the same way when the
    stored login expires or the model API refuses it.

    Raises:
        ValueError: If the host has no credential the relay can carry, its stored login has
            expired, or its Claude Code calls another API than Anthropic's or signs its calls
            in a way the relay cannot carry (an ``apiKeyHelper``, ``ANTHROPIC_CUSTOM_HEADERS``),
            or a base URL or certificate file it names cannot be used (see :func:`relay_for`).
    """
    found = _claude_login(api_key, os.environ if environ is None else environ, home)
    return replace(found, reread=partial(claude_login, api_key=api_key, environ=environ, home=home))


def _claude_login(api_key: str | None, environ: Mapping[str, str], home: Path | None) -> HostRelay:
    config = Path(environ.get('CLAUDE_CONFIG_DIR') or (home or Path.home()) / '.claude')
    settings = _settings(config / 'settings.json')
    applied = settings.get('env') if isinstance(settings.get('env'), dict) else {}
    env = {**environ, **{str(name): str(value) for name, value in applied.items()}}
    if any(env.get(f'CLAUDE_CODE_USE_{cloud}') for cloud in ('BEDROCK', 'VERTEX', 'FOUNDRY')):
        raise ValueError("The host relay serves the Anthropic API, not the host's cloud provider")
    if env.get('ANTHROPIC_CUSTOM_HEADERS'):
        raise ValueError(
            'The host relay cannot carry ANTHROPIC_CUSTOM_HEADERS, which can hold a credential'
        )
    upstream = env.get('ANTHROPIC_BASE_URL') or 'https://api.anthropic.com'
    sandbox = {'ANTHROPIC_BASE_URL': ENDPOINT}
    api_key = (api_key or '').strip()  # as an .env line leaves it
    if api_key:
        sandbox['ANTHROPIC_API_KEY'] = DUMMY
        return relay_for('anthropic', env, upstream, {'x-api-key': api_key}, sandbox, (), None)
    headers = {}
    if token := env.get('ANTHROPIC_AUTH_TOKEN', '').strip():
        headers['authorization'], sandbox['ANTHROPIC_AUTH_TOKEN'] = f'Bearer {token}', DUMMY
    if key := env.get('ANTHROPIC_API_KEY', '').strip():
        headers['x-api-key'], sandbox['ANTHROPIC_API_KEY'] = key, DUMMY
    if headers:
        return relay_for('anthropic', env, upstream, headers, sandbox, (), None)
    if settings.get('apiKeyHelper'):  # Claude Code asks it before a login token
        raise ValueError(
            "The host relay cannot run the host Claude Code's apiKeyHelper: set "
            'ANTHROPIC_API_KEY or CLAUDE_CODE_OAUTH_TOKEN'
        )
    sandbox['CLAUDE_CODE_OAUTH_TOKEN'] = DUMMY
    login = 'A Claude Code login is billed to its plan, not per token, so the USD cost is unknown'
    if token := env.get('CLAUDE_CODE_OAUTH_TOKEN', '').strip():
        headers = {'authorization': f'Bearer {token}'}
        return relay_for('anthropic', env, upstream, headers, sandbox, (), login)
    token, expires = _stored_login(config, environ)
    headers = {'authorization': f'Bearer {token}'}
    relay = relay_for('anthropic', env, upstream, headers, sandbox, (), login)
    return replace(relay, expires=expires)


def _settings(path: Path) -> dict:
    """Claude Code's user settings, or none."""
    try:
        settings = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return {}
    return settings if isinstance(settings, dict) else {}


def _keychain_item(environ: Mapping[str, str]) -> tuple[str, str]:
    """The keychain account and service the host's Claude Code keeps its login under on macOS,
    as Claude Code 2.1.337 names them: ``Claude Code-credentials``, with the first 8 hex digits
    of the SHA-256 of its config folder after a dash when ``CLAUDE_CONFIG_DIR`` names one (or
    ``CLAUDE_SECURESTORAGE_CONFIG_DIR``, which takes its place there, even empty)."""
    chosen = environ.get('CLAUDE_SECURESTORAGE_CONFIG_DIR')
    folder = environ.get('CLAUDE_CONFIG_DIR') if chosen is None else chosen
    digest = hashlib.sha256(unicodedata.normalize('NFC', folder or '').encode()).hexdigest()
    service = f'Claude Code-credentials-{digest[:8]}' if folder else 'Claude Code-credentials'
    if not (user := environ.get('USER')):
        import pwd  # macOS and Linux only, like the keychain this names

        user = pwd.getpwuid(os.getuid()).pw_name
    return (user if _KEYCHAIN_ACCOUNT.fullmatch(user) else 'claude-code-user'), service


def _stored_login(config: Path, environ: Mapping[str, str]) -> tuple[str, float | None]:
    """The access token of the login the host's ``claude`` keeps, and when it expires: in the
    login keychain on macOS (see :func:`_keychain_item`), else in ``.credentials.json`` in its
    config folder."""
    missing = (
        'No Claude Code credential on the host: set ANTHROPIC_API_KEY or '
        'CLAUDE_CODE_OAUTH_TOKEN, or log in with claude'
    )
    if sys.platform == 'darwin':
        account, service = _keychain_item(environ)
        found = subprocess.run(
            ['security', 'find-generic-password', '-a', account, '-s', service, '-w'],
            capture_output=True,
            text=True,
            check=False,
        )
        text = found.stdout if found.returncode == 0 else ''
    else:
        path = config / '.credentials.json'
        text = path.read_text(encoding='utf-8') if path.is_file() else ''
    if not text.strip():
        raise ValueError(missing)
    try:
        login = json.loads(text)['claudeAiOauth']
        token, expires = login['accessToken'], login.get('expiresAt')
    except (ValueError, TypeError, KeyError):  # the message never quotes the file
        raise ValueError("The host's stored Claude Code login cannot be read") from None
    if not isinstance(token, str) or not token:
        raise ValueError(missing)
    if not isinstance(expires, int | float):
        return token, None
    if expires / 1000 <= time.time():
        raise ValueError(
            "The host's Claude Code login has expired: run claude on the host to refresh it, "
            'or set CLAUDE_CODE_OAUTH_TOKEN'
        )
    return token, expires / 1000
