"""A headless build whose CLI ends with an error, such as a login that the model API refuses because
Claude Code on this machine has renewed the one that the build has a copy of."""

import json
import subprocess
from pathlib import Path

import pytest

from deepgym.factory import builder, builder_credentials, builder_steps
from tests import test_builder
from tests.test_builder import _install

pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.

_SAID = 'Failed to authenticate: OAuth token revoked. Set CLAUDE_CODE_OAUTH_TOKEN to a new token'
_LAST = {  # The event that ends a failed session of each CLI, shortened.
    'claude': {'type': 'result', 'subtype': 'success', 'is_error': True, 'result': f'{_SAID}.'},
    'codex': {'type': 'turn.failed', 'error': {'message': _SAID}},
}
_COPY = "It signed in with a copy of this machine's Claude Code login, which it cannot renew."


def _error(agent: str, last: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """The error of a headless build whose CLI prints the event *last* and exits 1."""

    def ends(argv: list[str], *_: object, **__: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 1, json.dumps(last) + '\n', '')

    monkeypatch.setattr(builder_steps, 'run_cli', ends)
    source = tmp_path / 'source'
    source.mkdir()
    with pytest.raises(ValueError) as ended:
        builder.build(
            *(str(source), agent, tmp_path / 'out'),
            **{'headless': True, 'mode': 'local', 'unsafe_local_qa': True},
        )
    return str(ended.value)


@pytest.mark.parametrize(
    ('agent', 'variable'),
    [
        ('claude', None),  # The login that Claude Code keeps on this machine.
        ('claude', 'CLAUDE_CODE_OAUTH_TOKEN'),
        ('claude', 'ANTHROPIC_API_KEY'),
        ('codex', 'CODEX_API_KEY'),
    ],
)
def test_a_build_says_why_its_cli_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agent: str, variable: str | None
) -> None:
    _install(agent, tmp_path, '', tmp_path, monkeypatch)  # A stand-in for the CLI on PATH.
    monkeypatch.delenv('ANTHROPIC_API_KEY')
    if variable:
        monkeypatch.setenv(variable, 'my-own')
    else:
        monkeypatch.delenv('CLAUDE_CODE_OAUTH_TOKEN', raising=False)
        login = {'CLAUDE_CODE_OAUTH_TOKEN': 'a-copied-token'}
        monkeypatch.setattr(builder_credentials, 'claude_credential', lambda: login)

    error = _error(agent, _LAST[agent], tmp_path, monkeypatch)

    assert error.startswith(f'{agent} exited with code 1. QA did not run. It said: {_SAID}.')
    assert (_COPY in error) == (variable is None)


def test_the_last_reply_of_a_cli_that_crashes_is_no_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install('claude', tmp_path, '', tmp_path, monkeypatch)
    reply = {'type': 'result', 'subtype': 'success', 'is_error': False, 'result': 'All is well.'}

    error = _error('claude', reply, tmp_path, monkeypatch)

    assert error == 'claude exited with code 1. QA did not run.'


def test_a_reason_that_repeats_the_key_is_shown_without_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install('claude', tmp_path, '', tmp_path, monkeypatch)
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'my-own-key')
    refused = {'type': 'result', 'is_error': True, 'result': 'It came with my-own\u200b-key'}

    assert 'It said: It came with [REDACTED].' in _error('claude', refused, tmp_path, monkeypatch)
