"""What the host relay finds of the host's own Claude Code credentials, endpoint and network
settings, read from stand-in homes and environments: the real host's are never read here."""

import hashlib
import json
import subprocess
import time
from pathlib import Path

import pytest

from deepgym import cli_claude_login
from deepgym.cli_host_login import DUMMY, ENDPOINT, claude_login, relay_for
from tests.cli_relay_stand_ins import certificates


def _claude(home: Path, settings: dict | None = None, login: dict | None = None) -> Path:
    config = home / '.claude'
    config.mkdir(parents=True, exist_ok=True)
    if settings is not None:
        (config / 'settings.json').write_text(json.dumps(settings))
    if login is not None:
        (config / '.credentials.json').write_text(json.dumps({'claudeAiOauth': login}))
    return home


@pytest.fixture
def linux(monkeypatch) -> None:
    """The stored login is the credentials file, as on a Linux host."""
    monkeypatch.setattr(cli_claude_login.sys, 'platform', 'linux')


def test_claude_takes_the_host_key_and_gives_the_sandbox_a_dummy(tmp_path) -> None:
    relay = claude_login(environ={'ANTHROPIC_API_KEY': ' sk-host-key '}, home=tmp_path)
    assert relay.upstream == 'https://api.anthropic.com'
    assert relay.headers == {'x-api-key': 'sk-host-key'}
    assert relay.env == {'ANTHROPIC_BASE_URL': ENDPOINT, 'ANTHROPIC_API_KEY': DUMMY}
    assert relay.paths == ('/v1/messages', '/v1/messages/count_tokens')
    assert relay.limit == 128 * 1024 * 1024
    assert relay.billing is None and relay.proxy is None and relay.trust == ()
    assert 'sk-host-key' not in repr(relay)


def test_claude_user_settings_win_over_the_environment_as_in_claude_code(tmp_path) -> None:
    settings = {'env': {'ANTHROPIC_BASE_URL': 'https://gateway.example/anthropic/'}}
    environ = {'ANTHROPIC_BASE_URL': 'https://other.example', 'ANTHROPIC_API_KEY': 'host-key'}
    relay = claude_login(environ=environ, home=_claude(tmp_path, settings))
    # The path stays on the host, which adds it to each request it forwards.
    assert relay.upstream == 'https://gateway.example/anthropic'
    assert relay.env['ANTHROPIC_BASE_URL'] == ENDPOINT


def test_claude_with_a_token_and_a_key_sends_both_as_claude_code_does(tmp_path) -> None:
    environ = {'ANTHROPIC_AUTH_TOKEN': 'gateway-token', 'ANTHROPIC_API_KEY': 'host-key'}
    relay = claude_login(environ=environ, home=tmp_path)
    assert relay.headers == {'authorization': 'Bearer gateway-token', 'x-api-key': 'host-key'}
    assert relay.env['ANTHROPIC_AUTH_TOKEN'] == relay.env['ANTHROPIC_API_KEY'] == DUMMY


def test_a_key_given_to_the_agent_is_the_only_credential(tmp_path) -> None:
    environ = {'ANTHROPIC_AUTH_TOKEN': 'host-token', 'ANTHROPIC_API_KEY': 'host-key'}
    relay = claude_login(api_key='given-key', environ=environ, home=tmp_path)
    assert relay.headers == {'x-api-key': 'given-key'}


def test_a_claude_code_login_token_is_a_login_with_no_usd_cost(tmp_path) -> None:
    relay = claude_login(environ={'CLAUDE_CODE_OAUTH_TOKEN': 'oauth-token'}, home=tmp_path)
    assert relay.headers == {'authorization': 'Bearer oauth-token'}
    assert relay.env['CLAUDE_CODE_OAUTH_TOKEN'] == DUMMY
    assert 'USD cost is unknown' in relay.billing
    assert relay.secrets == ('oauth-token',)


def test_a_short_placeholder_token_is_not_redacted_from_ordinary_text(tmp_path) -> None:
    # A local server that takes any token: hiding 'test' would refuse tasks and mangle replies.
    relay = claude_login(environ={'ANTHROPIC_AUTH_TOKEN': 'test'}, home=tmp_path)
    assert relay.headers == {'authorization': 'Bearer test'}
    assert relay.secrets == ()


def test_the_stored_claude_login_is_read_when_nothing_else_is_set(tmp_path, linux) -> None:
    login = {'accessToken': 'stored-token', 'expiresAt': (time.time() + 3600) * 1000}
    relay = claude_login(environ={}, home=_claude(tmp_path, login=login))
    assert relay.headers == {'authorization': 'Bearer stored-token'}
    assert relay.billing


def test_an_expired_stored_login_is_refused_without_showing_it(tmp_path, linux) -> None:
    login = {'accessToken': 'old-token', 'expiresAt': (time.time() - 60) * 1000}
    with pytest.raises(ValueError, match='expired') as refused:
        claude_login(environ={}, home=_claude(tmp_path, login=login))
    assert 'old-token' not in str(refused.value)


@pytest.mark.parametrize('token', ['padded-token ', 'two\nlines', 'tab\there'])
def test_a_credential_no_header_can_carry_is_refused_without_showing_it(
    tmp_path, linux, token
) -> None:
    # Sent anyway, the HTTP client's error would quote it.
    home = _claude(tmp_path, login={'accessToken': token})
    with pytest.raises(ValueError, match='cannot carry') as refused:
        claude_login(environ={}, home=home)
    assert token.split()[0] not in str(refused.value)


_WAYS = 'set ANTHROPIC_API_KEY or CLAUDE_CODE_OAUTH_TOKEN'
_LOG_IN = f'{_WAYS}, or log in with claude'
_ANOTHER_HOME = (
    'HOME is {home}, and a login is looked for there, not in your home folder /home/someone. '
    f'Run the command again with HOME=/home/someone in front of it, or {_WAYS}'
)
_CONFIG_DIR = {'CLAUDE_CONFIG_DIR': '/home/someone/.claude-work'}


@pytest.mark.parametrize(
    ('platform', 'environ', 'own', 'said'),
    [
        ('linux', {}, '{home}', _LOG_IN),
        ('linux', {}, '{home}/link', _LOG_IN),  # The same folder.
        ('linux', {}, None, _LOG_IN),  # The system knows no such user.
        ('linux', {}, '/home/someone', _ANOTHER_HOME),
        ('linux', _CONFIG_DIR, '/home/someone', _LOG_IN),  # The login is looked for in there.
        ('darwin', _CONFIG_DIR, '/home/someone', _ANOTHER_HOME),  # HOME has the keychain.
    ],
    ids=['own-home', 'a-link-to-it', 'no-such-user', 'another-home', 'config-dir', 'keychain'],
)
def test_no_claude_credential_is_refused_with_the_ways_that_help(
    platform: str, environ: dict, own: str | None, said: str, tmp_path, monkeypatch
) -> None:
    """With another HOME the person is logged in, and to log in again would not help."""
    (tmp_path / 'link').symlink_to(tmp_path)
    own = own and own.format(home=tmp_path)
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setattr(cli_claude_login, '_own_home', lambda: own)
    monkeypatch.setattr(cli_claude_login.sys, 'platform', platform)
    no_item = subprocess.CompletedProcess(['security'], 44, stdout='')
    monkeypatch.setattr(cli_claude_login.subprocess, 'run', lambda *_args, **_options: no_item)
    with pytest.raises(ValueError) as refused:
        claude_login(environ=environ, home=tmp_path)
    expected = f'No Claude Code credential on the host: {said.format(home=tmp_path)}'
    assert str(refused.value) == expected


def test_a_user_id_that_the_system_does_not_know_has_no_home(monkeypatch) -> None:
    """A container can be started with any."""
    monkeypatch.setattr('pwd.getpwuid', {}.__getitem__)
    assert cli_claude_login._own_home() is None


# As Claude Code 2.1.337 names its keychain item: the SHA-256 of its config folder when one is
# chosen, after a dash (here of '/Users/someone/.claude-work'), and $USER as the account.
_CHOSEN = '/Users/someone/.claude-work'
_KEYCHAIN = {
    'default': ({'USER': 'someone'}, 'someone', 'Claude Code-credentials'),
    'config-dir': (
        {'USER': 'someone', 'CLAUDE_CONFIG_DIR': _CHOSEN},
        'someone',
        'Claude Code-credentials-' + hashlib.sha256(_CHOSEN.encode()).hexdigest()[:8],
    ),
    # Hashed in NFC form: a folder named with an accent as two code points (NFD), as macOS
    # file names can come, names the item of its one-code-point form.
    'config-dir-decomposed': (
        {'USER': 'someone', 'CLAUDE_CONFIG_DIR': '/Users/someone/.claude-café'},
        'someone',
        'Claude Code-credentials-'
        + hashlib.sha256('/Users/someone/.claude-café'.encode()).hexdigest()[:8],
    ),
    'secure-storage-dir-empty': (
        {'USER': 'someone', 'CLAUDE_CONFIG_DIR': _CHOSEN, 'CLAUDE_SECURESTORAGE_CONFIG_DIR': ''},
        'someone',
        'Claude Code-credentials',
    ),
    'odd-user': ({'USER': 'some one'}, 'claude-code-user', 'Claude Code-credentials'),
}


@pytest.mark.parametrize(('environ', 'account', 'service'), _KEYCHAIN.values(), ids=_KEYCHAIN)
def test_the_macos_keychain_item_is_the_one_claude_code_keeps(
    tmp_path, monkeypatch, environ, account, service
) -> None:
    asked = []

    def security(argv: list[str], **options: object) -> subprocess.CompletedProcess:
        asked.append(argv)
        login = {'claudeAiOauth': {'accessToken': 'keychain-token'}}
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(login))

    monkeypatch.setattr(cli_claude_login.sys, 'platform', 'darwin')
    monkeypatch.setattr(cli_claude_login.subprocess, 'run', security)
    relay = claude_login(environ=environ, home=tmp_path)
    assert relay.headers == {'authorization': 'Bearer keychain-token'}
    assert asked == [['security', 'find-generic-password', '-a', account, '-s', service, '-w']]


@pytest.mark.parametrize(
    ('settings', 'environ', 'match'),
    [
        ({}, {'CLAUDE_CODE_USE_BEDROCK': '1', 'ANTHROPIC_API_KEY': 'k'}, 'Anthropic API'),
        ({}, {'ANTHROPIC_CUSTOM_HEADERS': 'x-gateway-key: g', 'ANTHROPIC_API_KEY': 'k'}, 'CUSTOM'),
        ({'apiKeyHelper': '/bin/echo key'}, {}, 'apiKeyHelper'),
    ],
    ids=['cloud-provider', 'custom-headers', 'api-key-helper'],
)
def test_claude_code_signing_the_relay_cannot_carry_is_refused(
    tmp_path, linux, settings, environ, match
) -> None:
    with pytest.raises(ValueError, match=match):
        claude_login(environ=environ, home=_claude(tmp_path, settings))


@pytest.mark.parametrize(
    'base_url',
    ['https://user:secret-in-url@gw.example', 'https://gw.example/v1?key=secret-in-url'],
)
def test_a_base_url_carrying_a_credential_is_refused_without_quoting_it(tmp_path, base_url) -> None:
    environ = {'ANTHROPIC_BASE_URL': base_url, 'ANTHROPIC_API_KEY': 'host-key'}
    with pytest.raises(ValueError, match='plain http') as refused:
        claude_login(environ=environ, home=tmp_path)
    assert 'secret-in-url' not in str(refused.value)


@pytest.mark.parametrize(
    'credential', [{'ANTHROPIC_API_KEY': 'k'}, {'CLAUDE_CODE_OAUTH_TOKEN': 'oauth-token'}]
)
def test_the_proxy_is_the_one_the_host_cli_would_use_from_its_settings(
    tmp_path, credential
) -> None:
    settings = {'env': {'HTTPS_PROXY': 'http://proxy.example:8080'}}
    relay = claude_login(environ=credential, home=_claude(tmp_path, settings))
    assert relay.proxy == 'http://proxy.example:8080'
    bypassed = {**credential, 'HTTPS_PROXY': 'http://p:1', 'NO_PROXY': 'anthropic.com'}
    assert claude_login(environ=bypassed, home=tmp_path).proxy is None


def test_a_certificate_file_that_cannot_be_read_fails_before_the_run(tmp_path) -> None:
    # Else the relay would fail once the run had started.
    environ = {'ANTHROPIC_API_KEY': 'k', 'NODE_EXTRA_CA_CERTS': str(tmp_path / 'missing.pem')}
    with pytest.raises(ValueError, match='certificate file'):
        claude_login(environ=environ, home=tmp_path)


@pytest.mark.parametrize(
    ('provider', 'names', 'trusted'),
    [
        ('anthropic', ('SSL_CERT_FILE', 'NODE_EXTRA_CA_CERTS', 'CODEX_CA_CERTIFICATE'), 2),
        ('openai', ('CODEX_CA_CERTIFICATE', 'SSL_CERT_FILE', 'NODE_EXTRA_CA_CERTS'), 1),
    ],
    ids=['claude-code-reads-both', 'codex-reads-its-own-first'],
)
def test_relay_for_keeps_the_certificate_files_the_host_cli_reads(
    tmp_path, provider, names, trusted
) -> None:
    authority, _, _ = certificates(tmp_path)
    files = {name: str(tmp_path / f'{name}.pem') for name in names}
    for path in files.values():
        Path(path).write_bytes(authority.read_bytes())
    relay = relay_for(provider, files, 'http://h/v1/', {}, {}, (), None)
    assert relay.trust == tuple(files[name] for name in names[:trusted])
    assert relay.upstream == 'http://h/v1'


@pytest.mark.parametrize('variable', ['https_proxy', 'ALL_PROXY', 'all_proxy'])
def test_the_proxy_comes_from_each_variable_the_cli_reads(tmp_path, variable) -> None:
    environ = {'ANTHROPIC_API_KEY': 'host-key', variable: 'http://proxy.example:3128'}
    assert claude_login(environ=environ, home=tmp_path).proxy == 'http://proxy.example:3128'


def test_claude_code_sends_its_api_key_before_a_login_token(tmp_path) -> None:
    environ = {'ANTHROPIC_API_KEY': 'host-key', 'CLAUDE_CODE_OAUTH_TOKEN': 'login-token'}
    relay = claude_login(environ=environ, home=tmp_path)
    assert relay.headers == {'x-api-key': 'host-key'}
    assert relay.billing is None


def test_an_api_key_helper_comes_before_a_login_token(tmp_path, linux) -> None:
    home = _claude(tmp_path, {'apiKeyHelper': '/bin/echo key'})
    with pytest.raises(ValueError, match='apiKeyHelper'):
        claude_login(environ={'CLAUDE_CODE_OAUTH_TOKEN': 'login-token'}, home=home)


def test_each_variable_the_api_key_helper_refusal_names_gets_past_it(
    tmp_path: Path, linux: None
) -> None:
    """It named CLAUDE_CODE_OAUTH_TOKEN too, which Claude Code reads after the helper."""
    home = _claude(tmp_path, {'apiKeyHelper': '/bin/echo key'})
    environ = {'CLAUDE_CODE_OAUTH_TOKEN': 'login-token'}
    with pytest.raises(ValueError, match='apiKeyHelper: set ') as refused:
        claude_login(environ=environ, home=home)
    for name in str(refused.value).rpartition(': set ')[2].split(' or '):
        assert claude_login(environ={**environ, name: 'host-value'}, home=home).headers


def test_claude_config_dir_holds_the_settings_and_the_stored_login(tmp_path, linux) -> None:
    chosen = tmp_path / 'chosen'
    chosen.mkdir()
    (chosen / 'settings.json').write_text(json.dumps({'env': {'ANTHROPIC_BASE_URL': 'https://g'}}))
    login = {'claudeAiOauth': {'accessToken': 'chosen-login-token'}}
    (chosen / '.credentials.json').write_text(json.dumps(login))
    relay = claude_login(environ={'CLAUDE_CONFIG_DIR': str(chosen)}, home=tmp_path)
    assert relay.upstream == 'https://g'
    assert relay.headers == {'authorization': 'Bearer chosen-login-token'}


def test_a_stored_login_is_read_again_where_it_was_found(tmp_path, linux) -> None:
    expires = int((time.time() + 3600) * 1000)
    home = _claude(tmp_path, login={'accessToken': 'login-token-1', 'expiresAt': expires})
    relay = claude_login(environ={}, home=home)
    assert relay.expires == expires / 1000
    # The host's claude refreshed it since: the relay reads it again when it needs to.
    _claude(tmp_path, login={'accessToken': 'login-token-2', 'expiresAt': expires + 1000})
    again = relay.reread()
    assert again.headers == {'authorization': 'Bearer login-token-2'}
    assert again.expires == (expires + 1000) / 1000


def test_a_stored_login_goes_through_the_proxy_of_the_settings_too(tmp_path, linux) -> None:
    settings = {'env': {'HTTPS_PROXY': 'http://proxy.example:8080'}}
    home = _claude(tmp_path, settings, login={'accessToken': 'stored-login-token'})
    assert claude_login(environ={}, home=home).proxy == 'http://proxy.example:8080'
