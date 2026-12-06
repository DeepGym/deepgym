"""Each CLI event is handed to the run's observers as it arrives with what is known by then
hidden: a value detection finds in it, and a credential the host relay read again in an
earlier poll. A copy taken as each event is handed over shows neither."""

import json

from deepgym import cli_runtime
from deepgym.agents import ClaudeCodeAgent
from deepgym.cli_host_login import HostRelay
from deepgym.cli_runtime import CliRequest
from deepgym.session import SandboxBackend
from tests.agents.test_cli_reply import claude, packet, prints
from tests.agents.test_cli_reply_choice import FRESH, _ReadAgain
from tests.agents.test_cli_reply_stored import _shown_by_a_tool
from tests.test_cli_runtime import request
from tests.test_sandboxes import _USERS, FakeSandbox


def _handed(run: CliRequest) -> list[str]:
    """Each event of *run* as JSON, when it was handed over."""
    seen: list[str] = []
    SandboxBackend(FakeSandbox(False, [_USERS])).run_cli(run, lambda e: seen.append(json.dumps(e)))
    return seen


def test_a_value_detection_finds_is_hidden_in_its_event_as_it_is_handed_over(monkeypatch):
    printed = _shown_by_a_tool('API_KEY=Xk9mQ2vLp7RtZ8wq\n', ClaudeCodeAgent)
    prints(monkeypatch, [printed, *claude('Done.')])

    assert 'Xk9mQ2vLp7RtZ8wq' not in _handed(request())[0]


def test_a_credential_the_relay_read_again_is_hidden_in_later_events_as_they_arrive(monkeypatch):
    monkeypatch.setattr(cli_runtime, 'Forwarder', _ReadAgain)  # FRESH from its first poll on
    ended = {'exit_code': 0, 'stop_reason': None}
    polls = iter([packet(claude('Looking.')[:1], None), packet(claude(f'Sent {FRESH}.'), ended)])
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: next(polls))
    relay = HostRelay(
        'anthropic', 'https://api.anthropic.com', {'x-api-key': 'sk-host'}, {}, (), None
    )
    run = CliRequest(
        argv=('claude', '-p', 'task'), env={}, provider='anthropic', timeout=5, relay=relay
    )

    assert FRESH not in _handed(run)[1]
