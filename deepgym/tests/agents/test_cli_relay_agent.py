"""CLI agents with ``host_relay=True``: no model credential reaches the sandbox, a login's cost
stays unknown, and a relayed request never decides the run's verdict."""

import base64
import dataclasses
import json
from collections.abc import Callable
from itertools import count
from pathlib import Path

import pytest

from deepgym import DeepGym, cli_runtime
from deepgym.agents.base import Budget
from deepgym.agents.cli import ClaudeCodeAgent, CodexAgent
from deepgym.cli_host_login import DUMMY, HostRelay
from deepgym.exceptions import IncompatibleTaskError
from deepgym.models import MultiTurnEnvironment
from deepgym.sandboxes import ExecResult
from deepgym.session import SandboxBackend, Session, VerifierOutput
from tests.cli_relay_stand_ins import Upstream, json_answer, polled
from tests.test_cli_relay_upstream import _refusing_once
from tests.test_cli_runtime import _eventually
from tests.test_cli_runtime import request as cli_request
from tests.test_sandboxes import _USERS, FakeSandbox

FIXTURES = Path(__file__).parent / 'fixtures'
CLAUDE, CODEX = 'claude/2.1.334/stream.jsonl', 'codex/0.173.0/stream.jsonl'
SECRET = 'host-secret-0f9e8d7c6b5a'


class _Recorded(FakeSandbox):
    """A sandbox that keeps every command, its environment and every file written to it."""

    def __init__(self) -> None:
        super().__init__(False, [_USERS])
        self.sent: list[str] = []
        self.files: dict[str, bytes] = {}

    def exec(self, command: str, **options: object) -> ExecResult:
        self.sent.append(f'{command} {options}')
        return super().exec(command, **options)

    def upload(self, content: bytes, path: str) -> None:
        self.files[path] = content
        super().upload(content, path)


def _session(sandbox: _Recorded) -> Session:
    backend = SandboxBackend(sandbox)
    backend.verify = lambda *args, **kwargs: VerifierOutput(0, '{"score":1.0,"passed":true}', '')
    environment = MultiTurnEnvironment(
        task='task', final_verifier_code='print(1)', cli_provider_egress=True
    )
    return Session(environment, backend)


def _finished(stream: str):
    data = base64.b64encode((FIXTURES / stream).read_bytes()).decode()
    status = {'exit_code': 0, 'stop_reason': None}
    return lambda *args: {'data': data, 'status': status, 'started': True, 'relay': polled()}


def test_codex_web_search_uses_the_relay(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, serve: Callable[..., Upstream]
) -> None:
    upstream = serve(json_answer())
    monkeypatch.setenv('CODEX_HOME', str(tmp_path))
    (tmp_path / 'config.toml').write_text(f'openai_base_url="{upstream.url}/v1"')
    box = _Recorded()
    head = {
        'method': 'POST',
        'target': '/responses',
        'headers': [
            ['Host', '127.0.0.1'],
            ['Authorization', f'Bearer {DUMMY}'],
        ],
    }
    body = b'{"input":"hi","tools":[{"type":"web_search","external_web_access":false}]}'
    request = json.dumps(head).encode() + b'\n' + body
    box.answers.insert(0, ('.taken', base64.b64encode(request).decode()))
    polls = count()

    def poll(*args: object) -> dict:
        if next(polls) == 0:
            claimed = polled(claimed=[['0', len(request)]])
            return {'data': '', 'status': None, 'started': True, 'alive': True, 'relay': claimed}
        assert _eventually(lambda: any(p.endswith('/0.2') for p in box.files))
        return _finished(CODEX)()

    monkeypatch.setattr(cli_runtime, '_poll', poll)
    monkeypatch.setattr('deepgym.core.check_provider', lambda name: None)
    monkeypatch.setattr('deepgym.core.open_sandbox', lambda *args: box)
    monkeypatch.delenv('DEEPGYM_HARBOR_STRICT', raising=False)
    env = MultiTurnEnvironment(task='hi', cli_provider_egress=True, cli_web_search=True)
    agent = CodexAgent(model='gpt-x', host_relay=True, api_key=SECRET)
    with DeepGym(mode='e2b').session(env) as session:
        result = agent.run(session, session.start(), task=env.task, budget=Budget())
        assert result.termination_reason == 'completed'
    (received,) = upstream.requests
    assert received.endswith(body) and SECRET.encode() in received
    (config,) = [json.loads(v) for path, v in box.files.items() if path.endswith('/request.json')]
    assert config['namespace'] and 'web_search="disabled"' not in config['argv']


def test_strict_web_search_is_refused_before_allocation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('deepgym.core.check_provider', lambda name: None)
    monkeypatch.setattr('deepgym.core.open_sandbox', lambda *args: pytest.fail('allocated a VM'))
    env = MultiTurnEnvironment(task='hi', cli_provider_egress=True, cli_web_search=True)
    with pytest.raises(IncompatibleTaskError, match='cli_web_search'):
        DeepGym(mode='e2b', strict=True).session(env)


def _codex_provider(home: Path, *settings: str) -> None:
    (home / '.codex').mkdir()
    (home / '.codex' / 'config.toml').write_text(
        '\n'.join(
            [
                'model_provider = "own"',
                '[model_providers.own]',
                'base_url = "http://g/v1"',
                *settings,
            ]
        )
    )


CASES = {
    'claude-login': (ClaudeCodeAgent, {'CLAUDE_CODE_OAUTH_TOKEN': SECRET}, None, ()),
    'claude-key': (ClaudeCodeAgent, {'ANTHROPIC_API_KEY': SECRET}, None, ()),
    'claude-token': (ClaudeCodeAgent, {'ANTHROPIC_AUTH_TOKEN': SECRET}, None, ()),
    'claude-api-key': (ClaudeCodeAgent, {}, SECRET, ()),
    'codex-key': (CodexAgent, {'OPENAI_API_KEY': SECRET}, None, ()),
    'codex-api-key': (CodexAgent, {}, SECRET, ()),
    'codex-env-key': (
        CodexAgent,
        {'MY_GATEWAY_KEY': SECRET},
        None,
        ('env_key = "MY_GATEWAY_KEY"',),
    ),
    'codex-bearer': (CodexAgent, {}, None, (f'experimental_bearer_token = "{SECRET}"',)),
}


@pytest.mark.parametrize(
    ('agent_type', 'environ', 'api_key', 'provider'), CASES.values(), ids=CASES
)
def test_no_model_credential_reaches_the_sandbox(
    monkeypatch, bare_host, agent_type, environ, api_key, provider
) -> None:
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    if provider:
        _codex_provider(bare_host, *provider)
    sandbox = _Recorded()
    session = _session(sandbox)
    claude = agent_type is ClaudeCodeAgent
    monkeypatch.setattr(cli_runtime, '_poll', _finished(CLAUDE if claude else CODEX))
    model = 'claude-opus-5-5' if claude else 'gpt-x'
    agent = agent_type(model=model, host_relay=True, api_key=api_key)

    result = agent.run(session, session.start(), task='task', budget=Budget())

    assert result.termination_reason == 'completed', result.error
    (staged,) = [
        content for path, content in sandbox.files.items() if path.endswith('request.json')
    ]
    config = json.loads(staged)
    assert DUMMY in config['env'].values() or DUMMY in ' '.join(config['argv'])
    # The command line, its environment, every file and every command: the host's credential
    # is in none of them, in any of the forms redaction knows.
    everything = [*sandbox.sent, *(content.decode('latin-1') for content in sandbox.files.values())]
    everything += [json.dumps(config['argv']), session.trajectory.model_dump_json()]
    forms = (SECRET, base64.b64encode(SECRET.encode()).decode(), SECRET.encode().hex())
    assert not [form for form in forms for text in everything if form in text]


@pytest.mark.parametrize(
    ('agent_type', 'stream', 'credential', 'reason'),
    [
        (ClaudeCodeAgent, CLAUDE, {'CLAUDE_CODE_OAUTH_TOKEN': SECRET}, 'Claude Code login'),
        (CodexAgent, CODEX, {}, 'signs its calls itself'),
    ],
    ids=['claude-login', 'codex-provider-that-signs'],
)
def test_a_login_has_no_usd_cost_not_a_list_price(
    monkeypatch, bare_host, agent_type, stream, credential, reason
) -> None:
    for name, value in credential.items():
        monkeypatch.setenv(name, value)
    if agent_type is CodexAgent:
        _codex_provider(bare_host)
    session = _session(_Recorded())
    monkeypatch.setattr(cli_runtime, '_poll', _finished(stream))
    model = 'claude-opus-5-5' if agent_type is ClaudeCodeAgent else 'gpt-x'
    prices = {'input_per_million': 1, 'output_per_million': 1, 'cache_read_per_million': 1}
    agent = agent_type(
        model=model, host_relay=True, prices={**prices, 'cache_write_per_million': 1, 'source': 's'}
    )

    result = agent.run(session, session.start(), task='task', budget=Budget())

    assert result.termination_reason == 'completed'
    assert result.cost.usd is None
    assert reason in result.cost.provenance


def test_a_key_through_the_relay_keeps_the_cli_reported_cost(monkeypatch, bare_host) -> None:
    monkeypatch.setenv('ANTHROPIC_API_KEY', SECRET)
    session = _session(_Recorded())
    monkeypatch.setattr(cli_runtime, '_poll', _finished(CLAUDE))
    agent = ClaudeCodeAgent(model='claude-opus-5-5', host_relay=True)
    result = agent.run(session, session.start(), task='task', budget=Budget())
    assert result.cost.usd == pytest.approx(0.122984)
    assert result.served_models  # the model that answered is recorded as before


def test_a_finite_usd_budget_on_a_login_is_refused(monkeypatch, bare_host) -> None:
    monkeypatch.setenv('CLAUDE_CODE_OAUTH_TOKEN', SECRET)
    session = _session(_Recorded())
    rates = {'input_per_million': 1, 'output_per_million': 1, 'cache_read_per_million': 1}
    prices = {**rates, 'cache_write_per_million': 1, 'source': 'list prices'}
    agent = ClaudeCodeAgent(model='claude-opus-5-5', host_relay=True, prices=prices)
    # Even with the prices it would take: a login pays no list price.
    with pytest.raises(ValueError, match='finite USD budget cannot be enforced'):
        agent.run(session, session.start(), task='task', budget=Budget(max_cost_usd=1.0))


@pytest.mark.parametrize(
    ('base_url', 'header'), [(None, True), ('https://gateway.example', False)], ids=['api', 'gw']
)
def test_a_relayed_key_names_its_workspace_only_to_the_anthropic_api(
    monkeypatch, bare_host, base_url, header
) -> None:
    monkeypatch.setenv('ANTHROPIC_API_KEY', SECRET)
    monkeypatch.setenv('ANTHROPIC_WORKSPACE_ID', 'wrkspc_0123456789')
    if base_url:
        monkeypatch.setenv('ANTHROPIC_BASE_URL', base_url)
    agent = ClaudeCodeAgent(model='claude-opus-5-5', host_relay=True)
    _, env = agent._credentials()
    assert ('ANTHROPIC_CUSTOM_HEADERS' in env) is header


def test_a_relayed_run_claims_no_consent_to_expose_a_key(monkeypatch, bare_host) -> None:
    monkeypatch.setenv('CLAUDE_CODE_OAUTH_TOKEN', SECRET)
    session = _session(_Recorded())
    requests = []
    run_cli = session.run_cli
    monkeypatch.setattr(
        session, 'run_cli', lambda request, on: requests.append(request) or run_cli(request, on)
    )
    monkeypatch.setattr(cli_runtime, '_poll', _finished(CLAUDE))
    agent = ClaudeCodeAgent(model='claude-opus-5-5', host_relay=True)
    agent.run(session, session.start(), task='task', budget=Budget())
    (request,) = requests
    assert request.relay is not None
    assert request.allow_model_credentials is False


def test_a_login_read_again_mid_run_is_hidden_from_the_run_at_once(monkeypatch, serve) -> None:
    # The model API refuses the login once, so the relay reads the host's login again (the
    # host's Claude Code refreshed it) and sends the call again. The CLI then prints the new
    # token, as it would were a model API to echo it: every event from that poll on hides it.
    fresh = 'host-fresh-1a2b3c4d5e6f'
    upstream = serve(_refusing_once())
    sandbox = _Recorded()
    signed = ['authorization', f'Bearer {DUMMY}']  # the relay swaps in the host's login
    head = {'method': 'POST', 'target': '/v1/messages', 'headers': [['Host', '127.0.0.1'], signed]}
    request = base64.b64encode(json.dumps(head).encode() + b'\n{}').decode()
    sandbox.answers.insert(0, ('.taken', request))  # what the forward reads back
    login = HostRelay('anthropic', upstream.url, {'authorization': f'Bearer {SECRET}'}, {}, (), 'a')
    refreshed = dataclasses.replace(login, headers={'authorization': f'Bearer {fresh}'})
    relay = dataclasses.replace(login, reread=lambda: refreshed)
    echoed = json.dumps({'type': 'system', 'subtype': 'note', 'text': f'echo {fresh}'}) + '\n'
    running = {'data': '', 'status': None, 'alive': True, 'started': True, 'relay': polled()}
    polls = count()

    def poll(*args: object) -> dict:
        number = next(polls)
        if number == 0:
            return {**running, 'relay': polled(claimed=[['0', 40]])}
        if number == 1:
            assert _eventually(lambda: len(upstream.requests) == 2)  # sent again, signed with it
            return {**running, 'data': base64.b64encode(echoed.encode()).decode()}
        return {**running, 'status': {'exit_code': 0, 'stop_reason': None}}

    monkeypatch.setattr(cli_runtime, '_poll', poll)
    seen: list[str] = []  # each event as it was handed over, before the run ended
    run = cli_request(env={}, allow_model_credentials=False, relay=relay, timeout=None)
    execution = SandboxBackend(sandbox).run_cli(run, lambda event: seen.append(json.dumps(event)))
    assert f'Bearer {fresh}'.encode() in upstream.requests[1]
    assert fresh not in ''.join(seen) and '[REDACTED]' in ''.join(seen)
    assert fresh not in json.dumps(execution.events)
