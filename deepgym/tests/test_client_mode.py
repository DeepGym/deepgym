"""Both clients refuse a word that is no mode. It was taken for ``auto``, so ``Docker`` could run
answers on this machine. No word, which is what an empty ``mode:`` in a config gives, is still
``auto``."""

from __future__ import annotations

import types

import pytest

from deepgym.async_core import AsyncDeepGym
from deepgym.core import DeepGym
from deepgym.integrations.verl import compute_score
from tests.test_integrations_verl_tool import verl  # noqa: F401 - the stand-in verl


def _refusal(word: str) -> str:
    return f'{word!r} is not a mode. Use local, daytona, auto, apple, docker, modal or e2b.'


@pytest.mark.parametrize('client', [DeepGym, AsyncDeepGym])
@pytest.mark.parametrize('word', ['Docker', 'dockr', 'local '])
def test_a_word_that_is_no_mode_is_refused(client: type, word: str) -> None:
    with pytest.raises(ValueError) as refused:
        client(mode=word)

    assert str(refused.value) == _refusal(word)


@pytest.mark.parametrize('client', [DeepGym, AsyncDeepGym])
@pytest.mark.parametrize('nothing', [None, ''])
def test_no_word_is_auto(
    monkeypatch: pytest.MonkeyPatch, client: type, nothing: str | None
) -> None:
    """Which is Daytona if there is a key, else this machine."""
    daytona = object()
    monkeypatch.setattr(client, '_init_daytona', staticmethod(lambda *args: daytona))
    monkeypatch.delenv('DAYTONA_API_KEY', raising=False)
    here = client(mode=nothing)
    monkeypatch.setenv('DAYTONA_API_KEY', 'a-key')
    there = client(mode=nothing)

    assert here._local_executor is not None and here._daytona is None
    assert there._local_executor is None and there._daytona is daytona


def test_a_mode_that_nothing_reads_is_not_looked_at() -> None:
    """A server runs the answers of its clients in its own mode."""
    AsyncDeepGym(api_url='http://127.0.0.1:9', mode='http')


def test_a_trainers_config_with_such_a_word_stops_it(
    verl: types.ModuleType,  # noqa: F811 - the fixture imported above
) -> None:
    """verl builds the session tool as its workers start. It hands ``reward_kwargs`` to the reward
    function with the first answer, not before."""
    with pytest.raises(ValueError) as tool:
        verl.DeepGymSessionTool({'environment': 'x', 'mode': 'Docker'}, None)
    with pytest.raises(ValueError) as reward:
        compute_score('x', 'an answer', mode='Docker')

    assert str(tool.value) == str(reward.value) == _refusal('Docker')
