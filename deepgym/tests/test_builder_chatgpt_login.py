"""The host Codex logins a Codex build will not start with, and the one it prefers."""

import base64
import json
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from deepgym.cli_codex_login import chatgpt_login
from deepgym.factory.build_store import load_builds
from deepgym.factory.builder import build
from tests import test_builder
from tests.test_builder import _install
from tests.test_builder_homes import _snapshot

source = test_builder.source  # The same fixture, bound here so pytest finds it by name.
pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.

_IN_AN_HOUR = int(time.time()) + 3600
_UNREADABLE = 'Your Codex ChatGPT login cannot be read: run `codex login`, or set OPENAI_API_KEY'


def _jwt(claims: dict[str, object]) -> str:
    """A JWT of *claims*, its signature too short for the trace's token finder to see it."""
    parts = [base64.urlsafe_b64encode(json.dumps(c).encode()) for c in ({'alg': 'none'}, claims)]
    return '.'.join([*(part.decode().rstrip('=') for part in parts), 'signature'])


def _chatgpt_login(expires: float) -> dict[str, Any]:
    """A Codex ChatGPT login as ``auth.json`` holds it, with fields a build has no use for. Its
    access token expires at *expires*; its id_token, with claims of its own, two hours sooner."""
    tokens = {
        'id_token': _jwt({'email': 'builder@example.invalid', 'exp': int(expires) - 7200}),
        'access_token': _jwt({'exp': int(expires)}),
        'refresh_token': 'rt-host-only',
        'account_id': 'acct-1',
        'host_only': 'not-for-a-build',
    }
    unused = {
        'personal_access_token': 'pat-host',
        'agent_identity': {'private_key': 'agent-key-host'},
        'bedrock_api_key': 'bedrock-key-host',
    }
    login = {'auth_mode': 'chatgpt', 'OPENAI_API_KEY': None, 'tokens': tokens}
    return {**login, 'last_refresh': '2026-12-08T21:15:00Z', **unused}


def _host_login(home: Path, login: dict[str, Any]) -> None:
    """Save *login* as the host Codex's ``auth.json`` in *home*."""
    (home / '.codex').mkdir()
    (home / '.codex/auth.json').write_text(json.dumps(login))


def test_a_codex_build_signs_in_with_the_host_chatgpt_login_it_cannot_renew(
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    builds_dir: Path,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """The copy has no refresh token, which works once, so the host's Codex stays signed in."""
    _install('codex', source, 'crash', tmp_path, monkeypatch)
    monkeypatch.delenv('CODEX_API_KEY')
    login = _chatgpt_login(time.time() + 3600)
    _host_login(tmp_path, login)
    host = _snapshot(tmp_path / '.codex')
    fake = tmp_path / 'codex'  # Keeps the login it was given, and prints every value in it.
    fake.write_text(
        f'#!{sys.executable}\nimport base64, json, os, stat, sys\nfrom pathlib import Path\n'
        "login = Path(os.environ['CODEX_HOME']) / 'auth.json'\n"
        'given = [login.read_text(), stat.S_IMODE(login.stat().st_mode)]\n'
        "Path('login.json').write_text(json.dumps(given))\n"
        "tokens = json.loads(given[0])['tokens']\n"
        "claims = base64.urlsafe_b64decode(tokens['id_token'].split('.')[1] + '==').decode()\n"
        "print(given[0], *tokens.values(), claims, sep='\\n', flush=True)\nsys.exit(17)\n"
    )
    workspace = tmp_path / 'output'

    ending = 'code 17. QA did not run. It signed in with a copy'
    with pytest.raises(ValueError, match=ending) as stopped:
        build(str(source), 'codex', workspace, headless=True, mode='docker')

    text, mode = json.loads((workspace / 'login.json').read_text())
    tokens = {name: login['tokens'][name] for name in ('id_token', 'access_token', 'account_id')}
    copy = {'auth_mode': 'chatgpt', 'last_refresh': login['last_refresh']}
    assert (json.loads(text), mode) == ({**copy, 'tokens': {**tokens, 'refresh_token': ''}}, 0o600)
    (record,) = load_builds(builds_dir)
    assert not (builds_dir / record.id / 'home/auth.json').exists()  # Gone with the CLI.
    assert _snapshot(tmp_path / '.codex') == host
    # The record, the session, what the builder printed (a UI build's <id>.log) and the error
    # the CLI prints hide it all.
    printed = capfd.readouterr()
    kept = [(builds_dir / f'{record.id}{suffix}').read_text() for suffix in ('.json', '.jsonl')]
    hidden = [*login['tokens'].values(), login['last_refresh'], 'builder@example.invalid']
    hidden += ['pat-host', 'bedrock-key-host', 'agent-key-host']  # Never copied at all.
    shown = ''.join([*kept, printed.out, printed.err, str(stopped.value)])
    assert [value for value in hidden if value in shown] == []


def _copy(tmp_path: Path, login: dict[str, Any]) -> tuple[dict[str, Any], frozenset[str]]:
    """The copy a build makes of the host *login*, and the values a trace hides."""
    (tmp_path / 'auth.json').write_text(json.dumps(login))
    text, secrets = chatgpt_login(tmp_path)
    return json.loads(text), secrets


def test_the_copy_keeps_only_the_tokens_codex_signs_in_with(tmp_path: Path) -> None:
    """And a trace hides the host's refresh token too, which the copy leaves out."""
    copy, secrets = _copy(tmp_path, _chatgpt_login(time.time() + 3600))
    assert sorted(copy['tokens']) == ['access_token', 'account_id', 'id_token', 'refresh_token']
    assert copy['tokens']['refresh_token'] == '' and 'rt-host-only' in secrets


def test_a_token_that_is_not_a_string_is_left_out(tmp_path: Path) -> None:
    login = _chatgpt_login(time.time() + 3600)
    login['tokens']['account_id'] = None
    assert 'account_id' not in _copy(tmp_path, login)[0]['tokens']


def test_a_login_that_names_no_mode_is_a_chatgpt_login(tmp_path: Path) -> None:
    login = _chatgpt_login(time.time() + 3600)
    del login['auth_mode']
    access = login['tokens']['access_token']
    copy, _ = _copy(tmp_path, login)
    assert 'auth_mode' not in copy and copy['tokens']['access_token'] == access


def _token(payload: bytes) -> str:
    """A JWT whose payload segment encodes *payload* as it is."""
    header, _, signature = _jwt({}).split('.')
    return '.'.join([header, base64.urlsafe_b64encode(payload).decode().rstrip('='), signature])


@pytest.fixture
def stops_before_it_starts(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch, builds_dir: Path
) -> Callable[[dict[str, Any], str], None]:
    """Check that a Codex build on a host with only this ChatGPT login stops with this
    refusal before it starts anything."""
    _install('codex', source, 'crash', tmp_path, monkeypatch)
    monkeypatch.delenv('CODEX_API_KEY')

    def check(login: dict[str, Any], refusal: str) -> None:
        _host_login(tmp_path, login)
        workspace = tmp_path / 'output'

        with pytest.raises(ValueError, match="host's Codex login: " + re.escape(refusal)):
            build(str(source), 'codex', workspace, headless=True, mode='docker')

        assert not workspace.exists() and not builds_dir.exists()

    return check


@pytest.mark.parametrize('access', [None, '', 123], ids=['missing', 'empty', 'number'])
def test_a_login_without_an_access_token_stops_the_build_before_it_starts(
    access: object, stops_before_it_starts: Callable[[dict[str, Any], str], None]
) -> None:
    login = _chatgpt_login(_IN_AN_HOUR)
    login['tokens']['access_token'] = access
    if access is None:
        del login['tokens']['access_token']
    refusal = 'No Codex credential on the host: set CODEX_API_KEY or OPENAI_API_KEY, or run '
    stops_before_it_starts(login, refusal + '`codex login`')


@pytest.mark.parametrize(
    'access',
    [
        pytest.param('opaque-not-a-jwt', id='opaque'),
        pytest.param(_jwt({'sub': 'no exp'}), id='no-exp'),
        pytest.param(_jwt({'exp': None}), id='exp-null'),
        pytest.param(_jwt({'exp': str(_IN_AN_HOUR)}), id='exp-string'),
        pytest.param(_jwt({'exp': True}), id='exp-bool'),
        # An hour ago in milliseconds, which read as seconds is far in the future.
        pytest.param(_jwt({'exp': int(time.time() * 1000) - 3_600_000}), id='exp-milliseconds'),
        pytest.param(_token(b'{"exp": NaN}'), id='exp-nan'),
        pytest.param(_token(b'{"exp": Infinity}'), id='exp-infinity'),
        pytest.param(_token(b'{"exp": -Infinity}'), id='exp-minus-infinity'),
        pytest.param(_token(b'{"exp": 1e999}'), id='exp-1e999'),
        pytest.param(_token(b'{"exp": 1' + b'0' * 400 + b'}'), id='exp-too-large-for-a-float'),
        pytest.param(_token(b'[' * 100_000 + b']' * 100_000), id='payload-nested-100k-deep'),
        pytest.param(_token(b'[]'), id='payload-a-list'),
        pytest.param(_token(b'not json'), id='payload-not-json'),
        pytest.param(_token(json.dumps({'exp': _IN_AN_HOUR}).encode('utf-16')), id='not-utf-8'),
        pytest.param(_jwt({}).replace('.e30.', '.a.'), id='payload-not-base64'),  # 1 character
    ],
)
def test_a_login_whose_expiry_cannot_be_read_stops_the_build_before_it_starts(
    access: str, stops_before_it_starts: Callable[[dict[str, Any], str], None]
) -> None:
    """The rule: the access token's exp is a finite number of seconds, not a bool, in the
    future. A malformed token can neither crash that check nor start a build."""
    login = _chatgpt_login(_IN_AN_HOUR)
    login['tokens']['access_token'] = access
    stops_before_it_starts(login, _UNREADABLE)


@pytest.mark.parametrize('mode', ['apikey', 'chatgptAuthTokens'])
def test_a_login_of_another_kind_stops_the_build_before_it_starts(
    mode: str, stops_before_it_starts: Callable[[dict[str, Any], str], None]
) -> None:
    """Tokens an app manages for Codex (chatgptAuthTokens) are not a ChatGPT login either."""
    login = {**_chatgpt_login(_IN_AN_HOUR), 'auth_mode': mode}
    refusal = "Codex's saved login on this machine is not a ChatGPT login: run `codex login`"
    stops_before_it_starts(login, refusal)


def test_an_expired_login_stops_the_build_before_it_starts(
    stops_before_it_starts: Callable[[dict[str, Any], str], None],
) -> None:
    refusal = "Codex's saved ChatGPT login on this machine has expired: run `codex login`"
    stops_before_it_starts(_chatgpt_login(time.time() - 60), refusal)


def test_an_api_key_on_the_host_wins_over_its_chatgpt_login(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install('codex', source, 'crash', tmp_path, monkeypatch)  # The host has CODEX_API_KEY.
    _host_login(tmp_path, _chatgpt_login(_IN_AN_HOUR))
    workspace = tmp_path / 'output'

    with pytest.raises(ValueError, match=r'code 17\. QA did not run\.$'):  # No ChatGPT advice.
        build(str(source), 'codex', workspace, headless=True, mode='docker')

    env = json.loads((workspace / 'env.json').read_text())
    assert env['CODEX_API_KEY'] == 'not-a-real-CODEX_API_KEY'
