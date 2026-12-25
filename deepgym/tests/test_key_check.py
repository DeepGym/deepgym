"""A sandbox provider's key with a line break in it is refused before anything runs. The error names
the variable, never the key. A key that works, or that the client itself judges, is left alone."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest

from deepgym.async_core import AsyncDeepGym
from deepgym.core import DeepGym
from deepgym.exceptions import DeepGymError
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
_KEPT = [_KEY, _KEY + ' ', ' ' + _KEY, _KEY + '\t', _KEY[:20] + ' ' + _KEY[20:]]
_VARIABLES = [
    ('e2b', 'E2B_API_KEY'),
    ('modal', 'MODAL_TOKEN_ID'),
    ('modal', 'MODAL_TOKEN_SECRET'),
    ('daytona', 'DAYTONA_API_KEY'),
    ('auto', 'DAYTONA_API_KEY'),
]


@pytest.fixture(autouse=True)
def _clients(monkeypatch: pytest.MonkeyPatch) -> None:
    """The providers' clients are installed, and no variable is set."""
    for provider in ('e2b', 'modal'):
        name = f'deepgym.sandboxes.{provider}'
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    for _, name in _VARIABLES:
        monkeypatch.delenv(name, raising=False)
    for client in (DeepGym, AsyncDeepGym):
        monkeypatch.setattr(client, '_init_daytona', staticmethod(lambda *args: object()))


def _refusal(name: str) -> str:
    return f'{name} holds a line break. Set it again without one.'


@pytest.mark.parametrize('client', [DeepGym, AsyncDeepGym])
@pytest.mark.parametrize('key', _BROKEN.values(), ids=_BROKEN)
@pytest.mark.parametrize(('mode', 'name'), _VARIABLES)
def test_a_key_with_a_line_break_is_refused(
    monkeypatch: pytest.MonkeyPatch, client: type, mode: str, name: str, key: str
) -> None:
    """In mode auto too, which goes on locally only when there is no key."""
    monkeypatch.setenv(name, key)

    with pytest.raises(DeepGymError) as refused:
        client(mode=mode)

    assert str(refused.value) == _refusal(name)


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

    assert _cli(command, str(scaffold('gym', 'function', tmp_path)), '--mode', 'e2b') == 1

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
