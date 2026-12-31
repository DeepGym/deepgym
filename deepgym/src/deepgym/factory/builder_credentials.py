"""Give the authoring CLI a home of its own and the host's login, and keep both out of traces."""

import logging
import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import unquote, unquote_plus, urlsplit

from deepgym.cli_claude_login import claude_credential, claude_env, claude_metrics_off
from deepgym.cli_codex_login import chatgpt_login, codex_home, openai_key
from deepgym.factory.build_store import builds_dir, left_in_homes
from deepgym.factory.builder_git import ENV as GIT_ENV
from deepgym.factory.builder_git import IDENTITY as GIT_IDENTITY
from deepgym.factory.builder_git import write_config
from deepgym.factory.builder_path import search_path
from deepgym.factory.builder_sandbox import KEYS
from deepgym.factory.builder_temp import temp_env
from deepgym.qa.report import QA_DIR_ENV
from deepgym.redaction import MIN_STREAM, Scrub, redactor

logger = logging.getLogger(__name__)

_RUNTIME = (
    'SHELL',
    'TMPDIR',
    'TMP',
    'TEMP',
    'TERM',
    'COLORTERM',
    'LANG',
    'LC_ALL',
    'LC_CTYPE',
    'USERPROFILE',
    'APPDATA',
    'LOCALAPPDATA',
    'SYSTEMROOT',
    'COMSPEC',
    'PATHEXT',
)
_HOMES = {'claude': 'CLAUDE_CONFIG_DIR', 'codex': 'CODEX_HOME'}
"""The variable naming the folder each CLI keeps its settings, login and transcripts in."""
# CLAUDE_CODE_SUBPROCESS_ENV_SCRUB is not among them: it conflicts with the build's sandbox settings
# on Linux. Those keep the login from the commands instead: see builder_sandbox.HIDDEN.
_CLAUDE = {
    # A second guard: --setting-sources '' already keeps the user's CLAUDE.md out (seen with
    # Claude Code 2.1.346).
    'CLAUDE_CODE_DISABLE_CLAUDE_MDS': '1',
    # No auto memory, even a new one in the build's home.
    'CLAUDE_CODE_DISABLE_AUTO_MEMORY': '1',
    # No branch, file names, commits or git user of a repository around the workspace in the
    # model's prompt.
    'CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS': '1',
    # No /login or /logout in a terminal build: a logout would revoke the host's own login.
    'DISABLE_LOGIN_COMMAND': '1',
    'DISABLE_LOGOUT_COMMAND': '1',
    # In a new config folder, a terminal Claude Code clones its plugin marketplace from GitHub,
    # over ssh with the account's keys when HTTPS fails (seen with Claude Code 2.1.346).
    'CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL': '1',
    # In a new home, a terminal Claude Code installs itself there again, 340 MB, a minute after
    # its start (seen with Claude Code 2.1.358). The host's own copy keeps updating itself.
    'DISABLE_AUTOUPDATER': '1',
}
# The values Claude Code reads a switch as on for, in any case and with spaces around (seen
# with Claude Code 2.1.346); any other value is off.
_ON = frozenset({'1', 'true', 'yes', 'on'})
# The switches besides Vertex that pick where Claude Code 2.1.346 sends its model requests, and
# so who pays: Amazon Bedrock, Bedrock's Mantle endpoint, Microsoft Foundry, Claude Platform on
# AWS and on Google Cloud, and a Claude apps gateway. Each is picked over Vertex. A build sets
# none of them up, so its Claude Code would send the requests on the host's Anthropic login or
# key, billed to another account than the host's. Its other CLAUDE_CODE_USE_* switches pick no
# provider.
_UNPASSED_PROVIDERS = (
    'CLAUDE_CODE_USE_BEDROCK',
    'CLAUDE_CODE_USE_MANTLE',
    'CLAUDE_CODE_USE_FOUNDRY',
    'CLAUDE_CODE_USE_ANTHROPIC_AWS',
    'CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD',
    'CLAUDE_CODE_USE_GATEWAY',
)
# The certificate files the host's Claude Code trusts besides the public ones, as for a gateway
# a private CA signed: passed with either endpoint, as real paths, which the sandbox of its
# commands has. Its proxy settings are not: a proxy URL can hold a password.
TRUST = ('NODE_EXTRA_CA_CERTS', 'SSL_CERT_FILE')
# How the host's Claude Code reaches Vertex: passed as the host sets them, with each
# VERTEX_REGION_<model> it sets.
_VERTEX = (
    'CLAUDE_CODE_USE_VERTEX',
    'ANTHROPIC_VERTEX_PROJECT_ID',
    'ANTHROPIC_VERTEX_BASE_URL',
    'CLAUDE_CODE_SKIP_VERTEX_AUTH',
    'CLOUD_ML_REGION',
    'GOOGLE_APPLICATION_CREDENTIALS',
)
_RENEW_CLAUDE = (
    "It signed in with a copy of this machine's Claude Code login, which it cannot renew. If that "
    'login was refused, it has expired, or it was renewed or revoked meanwhile: first start '
    '`claude`, which renews it or asks you to sign in. For long sessions, set '
    'CLAUDE_CODE_OAUTH_TOKEN from `claude setup-token`, or ANTHROPIC_API_KEY.'
)
_RENEW_CODEX = (
    "It signed in with a copy of Codex's saved ChatGPT login on this machine, which it cannot "
    'renew. If that login was refused, it is expired or revoked: run `codex login`, or set '
    'OPENAI_API_KEY for builds.'
)
_LOGIN = 'auth.json'
"""The file in a Codex home that holds its login."""


@dataclass(frozen=True)
class HostCredential:
    """The host CLI's login, as the authoring CLI reads it."""

    env: Mapping[str, str]
    """The variables that carry it."""
    files: Mapping[str, str]
    """The text of each file that carries it, by name in the CLI's home."""
    secrets: frozenset[str]
    """Every value in it a trace must not show."""
    renew: str = ''
    """What to do when the model API refuses it, for a login the CLI cannot renew."""


def host_credential(agent: Literal['claude', 'codex']) -> HostCredential:
    """Return the credential the host's own CLI would call its model with.

    The authoring CLI starts in a home of its own, where the host's stored login is not, so
    the builder passes it on: in variables (for Claude Code its Vertex settings, else its
    credential with its base URL and custom headers), or for Codex's ChatGPT login in a copy
    of its ``auth.json`` (see :func:`~deepgym.cli_codex_login.chatgpt_login`).

    Raises:
        ValueError: If the host has no credential the builder can pass.
    """
    if agent == 'codex':
        return _codex_credential()
    try:
        env = _claude_variables()
    except ValueError as exc:
        raise ValueError(f"DeepGym cannot use the host's Claude Code login: {exc}") from exc
    token = 'CLAUDE_CODE_OAUTH_TOKEN'
    copied = token in env and not claude_env().get(token)  # The saved login, not one you set.
    return HostCredential(env, {}, frozenset(_secrets(env)), _RENEW_CLAUDE if copied else '')


def _claude_variables() -> dict[str, str]:
    """The host Claude Code's Vertex settings, else its credential, base URL and custom headers,
    with the certificate files it trusts. The CLI makes its own calls, so no check of the host
    relay's applies. A model provider a build does not set up is refused (ValueError)."""
    env = claude_env()
    for name in _UNPASSED_PROVIDERS:
        if _on(env, name):
            raise ValueError(
                f'{name} is on: your Claude Code sends its model requests to a provider that '
                'DeepGym does not set up, so they would go out on your Anthropic login or key '
                f'instead. Unset {name} to use that login or key'
            )
    trust = {name: os.path.realpath(env[name]) for name in TRUST if env.get(name)}
    if _on(env, 'CLAUDE_CODE_USE_VERTEX'):
        return _vertex(env) | trust
    passed = ('ANTHROPIC_BASE_URL', 'ANTHROPIC_CUSTOM_HEADERS')
    return claude_credential() | {name: env[name] for name in passed if env.get(name)} | trust


def _on(env: Mapping[str, str], name: str) -> bool:
    """Whether Claude Code reads the switch *name* in *env* as on."""
    return env.get(name, '').strip().lower() in _ON


def _vertex(env: Mapping[str, str]) -> dict[str, str]:
    """The host's Vertex settings. Google's default credential file is in the host's home, not
    the CLI's, so the CLI gets its path; nothing of it is copied or written."""
    found = {
        name: value
        for name, value in env.items()
        if value and (name in _VERTEX or name.startswith('VERTEX_REGION_'))
    }
    config = Path(env.get('CLOUDSDK_CONFIG') or Path.home() / '.config' / 'gcloud')
    default = config / 'application_default_credentials.json'
    if 'GOOGLE_APPLICATION_CREDENTIALS' not in found and default.is_file():
        found['GOOGLE_APPLICATION_CREDENTIALS'] = str(default)
    return found


def _codex_credential() -> HostCredential:
    """The host Codex's API key, else its ChatGPT login."""
    folder = codex_home(os.environ)
    try:
        key = openai_key(os.environ, folder)
    except ValueError:
        try:
            auth, secrets = chatgpt_login(folder)
        except ValueError as exc:
            raise ValueError(f"DeepGym cannot use the host's Codex login: {exc}") from exc
        return HostCredential({}, {_LOGIN: auth}, secrets, _RENEW_CODEX)
    return HostCredential({'CODEX_API_KEY': key}, {}, frozenset({key}))


@contextmanager
def signed_in(home: Path, credential: HostCredential) -> Iterator[None]:
    """Keep the *credential*'s files in the CLI's *home*, readable by this user only, while
    the CLI runs. A file that was there already is left as it was."""
    written: list[Path] = []
    try:
        for name, text in credential.files.items():
            path = home / name
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            written.append(path)
            with open(fd, 'w') as file:
                file.write(text)
        yield
    finally:
        for path in written:
            path.unlink(missing_ok=True)


def remove_left_logins() -> None:
    """Remove the login copy from the home of every build that has ended. A build removes its
    own once its CLI exits, but one that was killed (SIGKILL), or stopped while it removed its
    copy, never could. A copy that cannot be removed is logged, and the build goes on."""
    for path in left_in_homes(builds_dir(), _LOGIN):
        try:
            path.unlink(missing_ok=True)
        except OSError as error:
            logger.warning('Could not remove the login copy %s: %s', path, error)


def authoring_env(
    agent: Literal['claude', 'codex'],
    workspace: Path,
    home: Path,
    credential: Mapping[str, str],
    binary: str,
) -> dict[str, str]:
    """Keep runtime settings, give the CLI its own *home*, and add the host's *credential*.

    *home* is the CLI's home folder and its config folder: it loads no settings, instructions,
    memory, shell startup files or login of the host's, and keeps its own state and transcripts
    there. Its ``PATH`` is the launchers in ``bin`` beside *home* (see :func:`search_path`) and
    the system's folders. Its git reads neither the system's config nor the host user's, uses no
    credential helper and commits as the builder. Codex filters its shell environment in its own
    arguments. The commands of both CLIs keep their temporary files in the workspace's ``.tmp``
    (see :func:`temp_env`). Neither CLI's git looks above the workspace, so a workspace inside
    the source's repository never reads that repository's config. Claude Code sends no metrics
    that the host's own doesn't send.
    """
    child = {name: os.environ[name] for name in _RUNTIME if name in os.environ}
    child['HOME'] = child[_HOMES[agent]] = str(home)
    child['PATH'] = search_path(home.parent / 'bin', binary)
    child.update(credential)
    child.update(GIT_ENV)
    child.update(GIT_IDENTITY)
    write_config(home)
    if agent == 'claude':
        child.update(claude_metrics_off())
        child.update(_CLAUDE)
    child.update(temp_env(agent, workspace, home))
    child['GIT_CEILING_DIRECTORIES'] = str(workspace.parent)
    child[QA_DIR_ENV] = str(workspace / 'qa')
    return child


def trace_scrubber(source: str, secrets: set[str]) -> Scrub:
    """Hide the *secrets*, the source's query and fragment, which it adds to them, and
    secret-looking values. One that is added to the *secrets* later is hidden from then on."""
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


def _secrets(credential: Mapping[str, str]) -> set[str]:
    """Each key and token in *credential*, and the value of each of its custom headers alone:
    a header can carry a gateway's token, which a command may print without its name. A
    `Bearer ` scheme is dropped, as the host relay drops it, so the token is hidden on its own
    too. A value too short to be one, such as `on`, is left out: the trace would hide it in
    every word."""
    headers = credential.get('ANTHROPIC_CUSTOM_HEADERS', '').splitlines()
    values = {line.partition(':')[2].strip().removeprefix('Bearer ') for line in headers}
    keys = {credential[key] for key in KEYS if key in credential}
    return keys | {value for value in values if len(value) >= MIN_STREAM}
