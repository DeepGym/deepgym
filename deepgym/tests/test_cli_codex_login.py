"""What the host relay finds of the host's own Codex credentials and endpoint, read from
stand-in homes and environments: the real host's are never read here."""

import json
import sys
from pathlib import Path

import pytest

from deepgym.cli_codex_login import codex_login
from deepgym.cli_host_login import DUMMY, ENDPOINT

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


def _codex(home: Path, config: str = '', auth: dict | None = None) -> Path:
    folder = home / '.codex'
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'config.toml').write_text(config)
    if auth is not None:
        (folder / 'auth.json').write_text(json.dumps(auth))
    return home


def _provider(base_url: str, *settings: str) -> str:
    return '\n'.join(
        ['model_provider = "own"', '[model_providers.own]', f'base_url = "{base_url}"', *settings]
    )


def _option(args: tuple[str, ...], name: str) -> object:
    """Read Codex's ``--config name=value`` among *args* as Codex parses it."""
    for option in args[1::2]:
        key, _, value = option.partition('=')
        if key == name:
            return tomllib.loads(f'value = {value}')['value']
    raise AssertionError(f'no --config {name}')


def test_codex_on_its_openai_provider_takes_the_host_key(tmp_path) -> None:
    relay = codex_login(environ={'OPENAI_API_KEY': 'sk-openai-key'}, home=_codex(tmp_path))
    assert relay.upstream == 'https://api.openai.com/v1'
    assert relay.headers == {'authorization': 'Bearer sk-openai-key'}
    assert relay.env == {'CODEX_API_KEY': DUMMY}
    assert _option(relay.args, 'openai_base_url') == ENDPOINT
    assert relay.paths == ('/responses', '/responses/compact')
    assert relay.limit == 512 * 1024 * 1024


def test_codex_reads_its_key_from_auth_json(tmp_path) -> None:
    home = _codex(tmp_path, auth={'OPENAI_API_KEY': 'sk-stored-key'})
    relay = codex_login(environ={}, home=home)
    assert relay.headers == {'authorization': 'Bearer sk-stored-key'}


def test_a_codex_chatgpt_login_is_refused(tmp_path) -> None:
    home = _codex(tmp_path, auth={'auth_mode': 'chatgpt', 'tokens': {'access_token': 'at-x'}})
    with pytest.raises(ValueError, match='ChatGPT login') as refused:
        codex_login(environ={}, home=home)
    assert 'at-x' not in str(refused.value)


def test_codex_on_a_provider_of_its_own_calls_it_as_the_host_does(tmp_path) -> None:
    config = _provider(
        'http://127.0.0.1:8080/v1', 'name = "Local server"', 'wire_api = "responses"',
        'requires_openai_auth = false', 'stream_max_retries = 7',
    )  # fmt: skip
    relay = codex_login(environ={}, home=_codex(tmp_path, config))
    assert relay.upstream == 'http://127.0.0.1:8080/v1'
    assert relay.headers == {} and relay.env == {}
    assert relay.billing and 'USD unknown' in relay.billing
    assert _option(relay.args, 'model_provider') == 'deepgym_relay'
    assert _option(relay.args, 'model_providers.deepgym_relay') == {
        'name': 'DeepGym host relay',
        'base_url': ENDPOINT,
        'wire_api': 'responses',
        'stream_max_retries': 7,
    }


def test_a_codex_provider_key_stays_on_the_host_under_a_name_of_the_relay(tmp_path) -> None:
    config = _provider('https://gateway.example/v1', 'env_key = "MY_GATEWAY_KEY"')
    home = _codex(tmp_path, config)
    relay = codex_login(environ={'MY_GATEWAY_KEY': 'gateway-secret'}, home=home)
    assert relay.headers == {'authorization': 'Bearer gateway-secret'}
    assert relay.env == {'DEEPGYM_RELAY_KEY': DUMMY}
    assert _option(relay.args, 'model_providers.deepgym_relay')['env_key'] == 'DEEPGYM_RELAY_KEY'
    assert 'MY_GATEWAY_KEY' not in ' '.join(relay.args)


def test_a_codex_provider_bearer_token_becomes_a_dummy_in_the_sandbox(tmp_path) -> None:
    config = _provider('https://gateway.example/v1', 'experimental_bearer_token = "bearer-x9"')
    relay = codex_login(environ={}, home=_codex(tmp_path, config))
    assert relay.headers == {'authorization': 'Bearer bearer-x9'}
    table = _option(relay.args, 'model_providers.deepgym_relay')
    assert table['experimental_bearer_token'] == DUMMY
    assert 'bearer-x9' not in ' '.join(relay.args)


def test_a_codex_provider_on_openai_auth_takes_the_host_openai_key(tmp_path) -> None:
    config = _provider('https://gateway.example/v1', 'requires_openai_auth = true')
    home = _codex(tmp_path, config, auth={'OPENAI_API_KEY': 'sk-auth-key'})
    relay = codex_login(environ={}, home=home)
    assert relay.headers == {'authorization': 'Bearer sk-auth-key'}
    assert relay.env == {'CODEX_API_KEY': DUMMY}
    assert _option(relay.args, 'model_providers.deepgym_relay')['requires_openai_auth'] is True


@pytest.mark.parametrize(
    'setting', ['http_headers = { "X-Key" = "secret" }', 'query_params = { "key" = "secret" }']
)
def test_a_codex_provider_setting_the_relay_cannot_carry_is_refused(tmp_path, setting) -> None:
    config = _provider('https://gateway.example/v1', setting)
    with pytest.raises(ValueError, match='cannot carry'):
        codex_login(environ={}, home=_codex(tmp_path, config))


def test_a_codex_provider_on_another_wire_api_is_refused(tmp_path) -> None:
    config = _provider('http://h/v1', 'wire_api = "chat"')
    with pytest.raises(ValueError, match='Responses API'):
        codex_login(environ={}, home=_codex(tmp_path, config))


def test_codex_calls_the_openai_base_url_of_its_config(tmp_path) -> None:
    home = _codex(tmp_path, 'openai_base_url = "https://gateway.example/v1"')
    relay = codex_login(environ={'OPENAI_API_KEY': 'sk-openai-key'}, home=home)
    assert relay.upstream == 'https://gateway.example/v1'


def test_codex_takes_codex_api_key_before_openai_api_key(tmp_path) -> None:
    environ = {'CODEX_API_KEY': 'sk-codex-key', 'OPENAI_API_KEY': 'sk-openai-key'}
    relay = codex_login(environ=environ, home=_codex(tmp_path))
    assert relay.headers == {'authorization': 'Bearer sk-codex-key'}


def test_codex_home_holds_the_config_it_reads(tmp_path) -> None:
    chosen = tmp_path / 'chosen'
    _codex(chosen, _provider('https://chosen.example/v1'))
    environ = {'CODEX_HOME': str(chosen / '.codex')}
    assert codex_login(environ=environ, home=tmp_path).upstream == 'https://chosen.example/v1'


@pytest.mark.parametrize(
    ('config', 'environ'),
    [
        ('', {'OPENAI_API_KEY': 'sk-openai-key'}),
        (_provider('https://g/v1', 'env_key = "GATEWAY_KEY"'), {'GATEWAY_KEY': 'gw-key-123'}),
    ],
    ids=['openai-key', 'provider-key'],
)
def test_a_codex_key_is_billed_per_token_so_its_cost_is_known(tmp_path, config, environ) -> None:
    assert codex_login(environ=environ, home=_codex(tmp_path, config)).billing is None


@pytest.mark.parametrize(
    'setting',
    ['env_key = "GATEWAY_KEY"', 'experimental_bearer_token = "config-token-123"'],
    ids=['env-key', 'bearer-token'],
)
def test_a_key_given_to_the_agent_takes_the_place_of_the_provider_key(tmp_path, setting) -> None:
    home = _codex(tmp_path, _provider('https://g/v1', setting))
    relay = codex_login(api_key='sk-given-key', environ={'GATEWAY_KEY': 'gw-key'}, home=home)
    assert relay.headers == {'authorization': 'Bearer sk-given-key'}


def test_a_key_given_for_a_provider_that_takes_none_is_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match='takes no key'):
        codex_login(
            api_key='sk-given-key', environ={}, home=_codex(tmp_path, _provider('http://g'))
        )


def test_a_legacy_top_level_profile_is_refused_as_codex_refuses_it(tmp_path) -> None:
    # Codex 0.172 no longer starts with it, so it never says which provider the host uses:
    # neither the profile's nor the top-level one is guessed.
    config = '\n'.join(
        [
            'profile = "work"',
            'model_provider = "own"',
            '[profiles.work]',
            'model_provider = "own"',
            '[model_providers.own]',
            'base_url = "https://work.example/v1"',
        ]
    )
    with pytest.raises(ValueError, match='legacy top-level profile key'):
        codex_login(environ={}, home=_codex(tmp_path, config))


def test_a_codex_key_is_read_again_where_it_was_found(tmp_path) -> None:
    relay = codex_login(environ={}, home=_codex(tmp_path, auth={'OPENAI_API_KEY': 'sk-key-1'}))
    _codex(tmp_path, auth={'OPENAI_API_KEY': 'sk-key-2'})  # codex login, since
    assert relay.reread().headers == {'authorization': 'Bearer sk-key-2'}
