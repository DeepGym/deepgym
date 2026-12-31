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

import os
import re
import ssl
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import httpx

from deepgym._cli_relay_worker import RELAY_PORT
from deepgym.cli_claude_login import _credential, _setup
from deepgym.redaction import MIN_STREAM

DUMMY = 'deepgym-host-relay'
"""What the sandbox CLI gets in place of each credential: enough to start, worth nothing."""

ENDPOINT = f'http://127.0.0.1:{RELAY_PORT}'
"""The sandbox CLI's base URL. The sandbox fills in the port its endpoint bound; the host adds
the path of its own base URL to each request it forwards."""

LOGIN_BILLING = 'A Claude Code login is not billed per token, so the USD cost is unknown'
"""Why the cost of what a Claude Code login paid for is unknown."""

# The header each of Claude Code's credential variables goes in, with its prefix.
_HEADERS = {
    'ANTHROPIC_AUTH_TOKEN': ('authorization', 'Bearer '),
    'ANTHROPIC_API_KEY': ('x-api-key', ''),
    'CLAUDE_CODE_OAUTH_TOKEN': ('authorization', 'Bearer '),
}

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
    config, settings, env = _setup(environ, home)
    if any(env.get(f'CLAUDE_CODE_USE_{cloud}') for cloud in ('BEDROCK', 'VERTEX', 'FOUNDRY')):
        raise ValueError("The host relay serves the Anthropic API, not the host's cloud provider")
    if env.get('ANTHROPIC_CUSTOM_HEADERS'):
        raise ValueError(
            'The host relay cannot carry ANTHROPIC_CUSTOM_HEADERS, which can hold a credential'
        )
    upstream = env.get('ANTHROPIC_BASE_URL') or 'https://api.anthropic.com'
    api_key = (api_key or '').strip()  # as an .env line leaves it
    found, expires = (
        ({'ANTHROPIC_API_KEY': api_key}, None)
        if api_key
        else _credential(config, settings, env, environ)
    )
    headers = {_HEADERS[name][0]: _HEADERS[name][1] + value for name, value in found.items()}
    sandbox = {'ANTHROPIC_BASE_URL': ENDPOINT, **dict.fromkeys(found, DUMMY)}
    billing = LOGIN_BILLING if 'CLAUDE_CODE_OAUTH_TOKEN' in found else None
    relay = relay_for('anthropic', env, upstream, headers, sandbox, (), billing)
    return replace(relay, expires=expires)
