"""Screens and console jobs with CLI agents on the host relay: the opt-in reaches the agent, and
Claude Code's model maximum is asked with what the host's own Claude Code calls the model API
with. Stand-ins only: the real host's credentials are never read here."""

import argparse
import json
import socketserver

import pytest
from pydantic import ValidationError

from deepgym import cli_screen, screen_runner
from deepgym.console.job_agents import build_agent
from deepgym.console.schemas import JobCreate

_FLAG = 'require --allow-model-credentials or --host-relay'


def _screen(agent: str, *flags: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    cli_screen.add_arguments(parser)
    return parser.parse_args(['--agent', agent, '--model', 'm', '--mode', 'e2b', *flags])


@pytest.mark.parametrize(
    ('agent', 'flags', 'taken'),
    [
        ('claude-code', ('--host-relay',), True),
        ('codex', ('--allow-model-credentials',), True),
        ('claude-code', (), False),
        ('claude-code', ('--host-relay', '--allow-model-credentials'), False),
        ('openai-completion', ('--host-relay',), False),
    ],
    ids=['relay', 'key', 'neither', 'both', 'not-a-cli-agent'],
)
def test_a_screen_takes_one_credential_choice_for_cli_agents(keys, agent, flags, taken) -> None:
    with pytest.raises(ValueError) as refused:  # no tasks: past the choice, the next check
        cli_screen.run(_screen(agent, *flags))
    assert (_FLAG not in str(refused.value)) is taken


@pytest.mark.parametrize(('host_relay', 'kind'), [(True, 'claude-code'), (False, 'codex')])
def test_a_console_job_hands_its_cli_agent_the_credential_choice(host_relay, kind) -> None:
    job = JobCreate(
        agent=kind,
        model='m',
        environments=['x'],
        max_seconds=60,
        allow_model_credentials=not host_relay,
        host_relay=host_relay,
    )
    agent = build_agent(job)
    assert (agent.host_relay, agent.allow_model_credentials) == (host_relay, not host_relay)


@pytest.mark.parametrize(
    'choice',
    [{}, {'host_relay': True, 'allow_model_credentials': True}],
    ids=['neither', 'both'],
)
def test_a_console_cli_job_needs_exactly_one_credential_choice(choice) -> None:
    with pytest.raises(ValidationError, match='one of them'):
        JobCreate(agent='claude-code', model='m', environments=['x'], max_seconds=60, **choice)


def test_a_console_job_of_another_agent_takes_no_host_relay() -> None:
    with pytest.raises(ValidationError, match='for CLI agents only'):
        JobCreate(agent='openai-completion', model='m', environments=['x'], host_relay=True)


@pytest.mark.parametrize(
    ('credential', 'signed'),
    [
        ({'CLAUDE_CODE_OAUTH_TOKEN': 'login-token-123'}, None),
        ({'ANTHROPIC_API_KEY': 'k-123'}, b'k-123'),
    ],
    ids=['login', 'key'],
)
def test_the_model_maximum_is_asked_with_the_host_key_and_never_on_a_login(
    serve, monkeypatch, tmp_path, credential, signed
) -> None:
    info = {
        'type': 'model',
        'id': 'claude-x',
        'display_name': 'X',
        'created_at': '2026-01-01T00:00:00Z',
        'max_tokens': 128000,
        'capabilities': {'effort': {'supported': True, 'max': {'supported': True}}},
    }

    def respond(handler: socketserver.StreamRequestHandler) -> None:
        body = json.dumps(info).encode()
        head = b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n'
        handler.wfile.write(head % len(body) + body)

    models = serve(respond)
    for name in ('ANTHROPIC_API_KEY', 'CLAUDE_CODE_OAUTH_TOKEN', 'ANTHROPIC_AUTH_TOKEN'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('ANTHROPIC_BASE_URL', models.url)
    monkeypatch.setenv('ANTHROPIC_WORKSPACE_ID', 'wrkspc_0123456789')
    for name, value in credential.items():
        monkeypatch.setenv(name, value)

    found = screen_runner._anthropic_maximum('claude-x', host_relay=True)
    if signed is None:  # a login carries Claude Code's own calls, never one of DeepGym's
        assert (found, models.requests) == (None, [])
        return
    assert found == ('claude-x', 'max', 128000)
    (asked,) = models.requests
    assert asked.startswith(b'GET /v1/models/claude-x')
    assert signed in asked  # in the header the installed SDK signs with
    assert b'anthropic-workspace-id' not in asked.lower()  # a gateway's URL: no workspace


@pytest.mark.parametrize(
    ('flag', 'relayed'), [('--host-relay', True), ('--allow-model-credentials', False)]
)
def test_a_screen_hands_its_cli_agents_the_credential_choice(
    monkeypatch, tmp_path, keys, flag, relayed
):
    from deepgym import screen_tasks
    from deepgym.models import MultiTurnEnvironment

    class BuiltError(Exception):
        """The runner was built: the screen stops here."""

    def make_runner(dg, kind, **options):
        raise BuiltError(options)

    env = MultiTurnEnvironment(task='t', final_verifier_code='print(1)', cli_provider_egress=True)
    monkeypatch.setattr(screen_tasks, 'resolve_screen_tasks', lambda *args, **kwargs: {'t': env})
    monkeypatch.setattr('deepgym.DeepGym', lambda mode: argparse.Namespace(backend=mode))
    monkeypatch.setattr(screen_runner, 'make_runner', make_runner)
    args = _screen('claude-code', flag, '--out', str(tmp_path / 'screen.jsonl'))
    with pytest.raises(BuiltError) as built:
        cli_screen.run(args)
    (options,) = built.value.args
    assert (options['host_relay'], options['allow_model_credentials']) == (relayed, not relayed)
