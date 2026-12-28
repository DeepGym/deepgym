"""A sandbox provider's key with a line break or another character that no key has is refused before
anything runs. The error names the variable, never the key. A key that works, or that the client
itself judges, is left alone."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from deepgym.async_core import AsyncDeepGym
from deepgym.core import DeepGym
from deepgym.exceptions import DeepGymError, ProviderUnavailableError
from deepgym.factory.scaffold import scaffold
from deepgym.qa.difficulty import client_from_env
from tests.test_factory import _cli

_KEY = 'made-up-' + '0a1b2c3d' * 5
_BROKEN = {
    'at its end': _KEY + '\n',
    'in its middle': _KEY[:20] + '\n' + _KEY[20:],
    'at its start': '\r\n' + _KEY,
    'a return alone': _KEY[:20] + '\r' + _KEY[20:],
}
_ODD = {
    'a typographic quote': _KEY + '\u2019',
    'a no-break space': '\u00a0' + _KEY,
    'a control character': _KEY[:20] + '\x1b' + _KEY[20:],
    'the last ASCII character': _KEY + '\x7f',
    'a byte that is no text': _KEY + '\udce2',
}
_KEPT = [_KEY, _KEY + ' ', ' ' + _KEY, _KEY[:20] + ' ' + _KEY[20:]]
_VARIABLES = [
    ('e2b', 'E2B_API_KEY'),
    ('modal', 'MODAL_TOKEN_ID'),
    ('modal', 'MODAL_TOKEN_SECRET'),
    ('daytona', 'DAYTONA_API_KEY'),
    ('auto', 'DAYTONA_API_KEY'),
    (None, 'DAYTONA_API_KEY'),
]


_MODAL_IS_HERE = importlib.util.find_spec('modal') is not None


@pytest.fixture(autouse=True)
def modal_file(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """The providers' clients are installed, and no variable is set. Returns what Modal's own file
    holds."""
    for name in ('deepgym.sandboxes.e2b', 'deepgym.sandboxes.modal', 'modal', 'modal.config'):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    for _, name in _VARIABLES:
        monkeypatch.delenv(name, raising=False)
    for client in (DeepGym, AsyncDeepGym):
        monkeypatch.setattr(client, '_init_daytona', staticmethod(lambda *args: object()))
    file: dict[str, str] = {}

    def get(setting: str) -> str | None:  # a variable goes before the file
        return os.environ.get(f'MODAL_{setting.upper()}', file.get(setting))

    sys.modules['modal.config'].config = types.SimpleNamespace(get=get)
    return file


def _refusal(name: str) -> str:
    return f'{name} holds a line break. Set it again without one.'


def _odd(name: str) -> str:
    return f'{name} holds a character that no key has. Set it again.'


@pytest.mark.parametrize('client', [DeepGym, AsyncDeepGym])
@pytest.mark.parametrize('broken', [*_BROKEN, *_ODD])
@pytest.mark.parametrize(('mode', 'name'), _VARIABLES)
def test_a_key_with_a_character_that_no_key_has_is_refused(
    monkeypatch: pytest.MonkeyPatch, client: type, mode: str, name: str, broken: str
) -> None:
    """In mode auto too, which goes on locally only when there is no key."""
    monkeypatch.setenv(name, (_BROKEN | _ODD)[broken])

    with pytest.raises(ProviderUnavailableError) as refused:
        client(mode=mode)

    assert str(refused.value) == (_refusal if broken in _BROKEN else _odd)(name)


@pytest.mark.parametrize('setting', ['token_id', 'token_secret'])
def test_so_is_one_in_modals_own_file_unless_a_variable_stands_before_it(
    setting: str, modal_file: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    modal_file[setting] = _KEY + '\t'
    with pytest.raises(ProviderUnavailableError) as refused:
        DeepGym(mode='modal')
    assert str(refused.value) == _odd(f"{setting} in Modal's configuration file")

    monkeypatch.setenv(f'MODAL_{setting.upper()}', _KEY)
    DeepGym(mode='modal')


@pytest.mark.skipif(not _MODAL_IS_HERE, reason='needs the client')
def test_modals_client_finds_the_same_token_and_never_gets_it(tmp_path: Path) -> None:
    """With the client itself, which reads its file as it is imported."""
    (file := tmp_path / 'modal.toml').touch(0o600)
    secret = _KEY + '\u2019'
    file.write_text(f'[me]\nactive = true\ntoken_id = "{_KEY}"\ntoken_secret = "{secret}"\n')
    gym = scaffold('gym', 'function', tmp_path)
    deepgym = [sys.executable, '-c', 'from deepgym.cli import main; main()']
    nowhere = {'MODAL_SERVER_URL': 'http://127.0.0.1:9', 'HOME': str(tmp_path)}

    ended = subprocess.run(
        [*deepgym, 'check', str(gym), '--mode', 'modal'],
        env=os.environ | nowhere | {'MODAL_CONFIG_PATH': str(file)},
        capture_output=True,
        text=True,
        timeout=120,  # with the token, its client would ask again and again
    )

    said = _odd("token_secret in Modal's configuration file")
    assert ended.returncode == 2 and ended.stderr.endswith(f'Error: {said}\n')
    assert _KEY not in ended.stdout + ended.stderr


@pytest.mark.parametrize('client', [DeepGym, AsyncDeepGym])
@pytest.mark.parametrize(('mode', 'name'), _VARIABLES)
def test_a_tab_is_refused_only_for_the_client_that_sends_none(
    monkeypatch: pytest.MonkeyPatch, client: type, mode: str, name: str
) -> None:
    monkeypatch.setenv(name, _KEY + '\t')
    if mode != 'modal':
        client(mode=mode)
        return
    with pytest.raises(ProviderUnavailableError) as refused:
        client(mode=mode)
    assert str(refused.value) == _odd(name)


@pytest.mark.parametrize('key', _BROKEN.values(), ids=_BROKEN)
def test_so_is_one_given_in_python(key: str) -> None:
    for make in (
        lambda: DeepGym(api_key=key),
        lambda: AsyncDeepGym(api_key=key, mode='daytona'),
        lambda: AsyncDeepGym(api_key=key, api_url='http://127.0.0.1:9'),
    ):
        with pytest.raises(DeepGymError) as refused:
            make()
        assert str(refused.value) == _refusal('api_key')


@pytest.mark.parametrize('command', ['qa', 'check'])
def test_the_command_ends_with_it_before_anything_runs(
    command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    monkeypatch.setenv('E2B_API_KEY', _BROKEN['in its middle'])
    monkeypatch.setattr('deepgym.core.open_sandbox', lambda *args: pytest.fail('a run began'))

    assert _cli(command, str(scaffold('gym', 'function', tmp_path)), '--mode', 'e2b') == 2

    assert capsys.readouterr().err == f'Error: {_refusal("E2B_API_KEY")}\n'
    assert not (tmp_path / 'reports').exists()


@pytest.mark.parametrize('client', [DeepGym, AsyncDeepGym])
@pytest.mark.parametrize('key', [*_KEPT, '', None])
@pytest.mark.parametrize(('mode', 'name'), _VARIABLES)
def test_any_other_key_is_left_as_it_is(
    monkeypatch: pytest.MonkeyPatch, client: type, mode: str, name: str, key: str | None
) -> None:
    """A space at its end, say: the client sends it, and it works. Or none at all."""
    if key is not None:
        monkeypatch.setenv(name, key)

    client(mode=mode)

    assert os.environ.get(name) == key


def test_a_key_that_nothing_uses_is_not_looked_at(monkeypatch: pytest.MonkeyPatch) -> None:
    for _, name in _VARIABLES:
        monkeypatch.setenv(name, _BROKEN['at its end'])

    assert DeepGym(mode='local').backend == 'local'
    AsyncDeepGym(mode='local')
    AsyncDeepGym(api_url='http://127.0.0.1:9')


def test_the_key_of_the_difficulty_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OPENAI_API_KEY', _BROKEN['in its middle'])
    with pytest.raises(DeepGymError) as refused:
        client_from_env('a-model')
    assert str(refused.value) == _refusal('OPENAI_API_KEY')

    monkeypatch.setenv('OPENAI_API_KEY', _KEY + ' ')
    assert client_from_env('a-model').model == 'a-model'


def test_the_log_of_a_servers_address_has_no_password(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level('INFO', logger='deepgym.async_core'):
        AsyncDeepGym(api_url='http://127.0.0.1:9')
        AsyncDeepGym(api_url='http://me:' + _KEY + '@127.0.0.1:9')

    assert 'HTTP mode: http://127.0.0.1:9' in caplog.text and _KEY not in caplog.text
