"""A CLI request with a host relay (:func:`deepgym.cli_relay.check_relayed`): it takes no key, it
is for the relay's own CLI, and no host credential can reach the sandbox through it."""

import pytest
from pydantic import ValidationError

from deepgym.cli_host_login import HostRelay
from deepgym.cli_runtime import CliRequest

KEY = 'sk-host-key-123'


def _relay(handed: dict[str, str] | None = None) -> HostRelay:
    return HostRelay(
        'anthropic', 'https://api.anthropic.com', {'x-api-key': KEY}, handed or {}, (), None
    )


def _request(**changes: object) -> CliRequest:
    fields = {'argv': ('claude', '-p', 'task'), 'env': {}, 'provider': 'anthropic', 'timeout': 5}
    return CliRequest(**{**fields, 'relay': _relay(), **changes})


def test_a_relayed_request_keeps_the_host_credential_out_of_its_output() -> None:
    assert KEY in _request().secrets  # redacted from what the run shows
    with pytest.raises(ValidationError, match='argv cannot contain the host credential'):
        _request(argv=('claude', '-p', f'use {KEY}'))


def test_a_request_whose_relay_would_hand_the_sandbox_a_credential_is_refused() -> None:
    # The finders give the sandbox dummies only; a request checks that it is so.
    with pytest.raises(ValidationError, match='would put a host credential'):
        _request(relay=_relay({'ANTHROPIC_API_KEY': KEY}))


@pytest.mark.parametrize(
    ('changes', 'match'),
    [
        ({'provider': 'openai', 'argv': ('codex', 'exec')}, 'not for the openai CLI'),
        ({'env': {'ANTHROPIC_API_KEY': 'sk-key-in-the-sandbox'}}, 'only the workspace header'),
    ],
    ids=['another-cli', 'a-key-in-env'],
)
def test_a_relayed_request_takes_no_key_and_only_its_own_cli(changes, match) -> None:
    with pytest.raises(ValidationError, match=match):
        _request(**changes)
