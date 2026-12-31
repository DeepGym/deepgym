"""Find what the host's own Claude Code calls its model with: its environment with its user
settings over it, and its credential, a key or token else its stored login. The host relay
(:mod:`deepgym.cli_host_login`) and a build's Claude Code
(:mod:`deepgym.factory.builder_credentials`) both read it here."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
from collections.abc import Mapping
from pathlib import Path

# The keychain account Claude Code 2.1.337 files its login under: $USER, else the account's
# name, when it is made of these characters; else its own fixed name.
_KEYCHAIN_ACCOUNT = re.compile(r'[a-zA-Z0-9._-]+')
# What keeps Claude Code from sending metrics, to Anthropic and others, besides its requests
# (https://code.claude.com/docs/en/data-usage).
_METRICS_OFF = (
    'DISABLE_TELEMETRY',
    'DISABLE_ERROR_REPORTING',
    'DO_NOT_TRACK',
    'CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC',
)


def claude_env() -> dict[str, str]:
    """The host Claude Code's environment, with its user settings' ``env`` over it."""
    return _setup(os.environ, None)[2]


def claude_metrics_off() -> dict[str, str]:
    """The variables that keep another Claude Code from sending the metrics that the host's own
    doesn't send, as the host sets them: some are on for any value, 0 too."""
    host = claude_env()
    return {name: host[name] for name in _METRICS_OFF if name in host}


def claude_credential() -> dict[str, str]:
    """The host Claude Code's credential by the variable it reads it from, found as
    :func:`deepgym.cli_host_login.claude_login` finds it but with no relay check, for a CLI
    that makes its own calls. Raises ValueError when the host has none."""
    return _credential(*_setup(os.environ, None), os.environ)[0]


def _setup(environ: Mapping[str, str], home: Path | None) -> tuple[Path, dict, dict[str, str]]:
    """Claude Code's config folder, its user settings, and its environment with them over it."""
    config = Path(environ.get('CLAUDE_CONFIG_DIR') or (home or Path.home()) / '.claude')
    settings = _settings(config / 'settings.json')
    applied = settings.get('env') if isinstance(settings.get('env'), dict) else {}
    return config, settings, {**environ, **{str(k): str(v) for k, v in applied.items()}}


def _credential(
    config: Path, settings: dict, env: Mapping[str, str], environ: Mapping[str, str]
) -> tuple[dict[str, str], float | None]:
    """The credential by the variable Claude Code reads it from, and when a stored login (passed
    as ``CLAUDE_CODE_OAUTH_TOKEN``) expires. See :func:`deepgym.cli_host_login.claude_login`
    for the order."""
    names = ('ANTHROPIC_AUTH_TOKEN', 'ANTHROPIC_API_KEY')
    if found := {name: value for name in names if (value := env.get(name, '').strip())}:
        return found, None
    if settings.get('apiKeyHelper'):  # Claude Code asks it before a login token
        raise ValueError(
            "DeepGym cannot run the host Claude Code's apiKeyHelper: set ANTHROPIC_API_KEY"
        )
    if token := env.get('CLAUDE_CODE_OAUTH_TOKEN', '').strip():
        return {'CLAUDE_CODE_OAUTH_TOKEN': token}, None
    token, expires = _stored_login(config, environ)
    return {'CLAUDE_CODE_OAUTH_TOKEN': token}, expires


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


def _no_login(environ: Mapping[str, str]) -> str:
    """What to say when the host has no credential. A login may be there all the same: it is
    looked for under ``HOME``, which can be another folder than the user's own, unless
    ``CLAUDE_CONFIG_DIR`` names its place. macOS finds the keychain by ``HOME`` even then."""
    said = 'No Claude Code credential on the host'
    ways = 'set ANTHROPIC_API_KEY or CLAUDE_CODE_OAUTH_TOKEN'
    elsewhere = sys.platform != 'darwin' and environ.get('CLAUDE_CONFIG_DIR')
    home, own = Path.home(), _own_home()
    if elsewhere or own is None or os.path.realpath(home) == os.path.realpath(own):
        return f'{said}: {ways}, or log in with claude'
    return (
        f'{said}: HOME is {home}, and a login is looked for there, not in your home folder {own}. '
        f'Run the command again with HOME={own} in front of it, or {ways}'
    )


def _own_home() -> str | None:
    """The home folder that the system names for this user, or None where it names none."""
    if os.name != 'posix':
        return None
    import pwd

    try:
        return pwd.getpwuid(os.getuid()).pw_dir
    except KeyError:  # a container started with a user id of its own
        return None


def _stored_login(config: Path, environ: Mapping[str, str]) -> tuple[str, float | None]:
    """The access token of the login the host's ``claude`` keeps, and when it expires: in the
    login keychain on macOS (see :func:`_keychain_item`), else in ``.credentials.json`` in its
    config folder."""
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
        raise ValueError(_no_login(environ))
    try:
        login = json.loads(text)['claudeAiOauth']
        token, expires = login['accessToken'], login.get('expiresAt')
    except (ValueError, TypeError, KeyError):  # the message never quotes the file
        raise ValueError("The host's stored Claude Code login cannot be read") from None
    if not isinstance(token, str) or not token:
        raise ValueError(_no_login(environ))
    if not isinstance(expires, int | float):
        return token, None
    if expires / 1000 <= time.time():
        raise ValueError(
            "The host's Claude Code login has expired: run claude on the host to refresh it, "
            'or set CLAUDE_CODE_OAUTH_TOKEN'
        )
    return token, expires / 1000
