"""Screen attempts on the host relay, run through make_runner as `deepgym screen --host-relay`
builds it, on a host whose credential has no per-token price: the output limit Claude Code gets,
and that every attempt, a failed one included, and the screen's summary say why its cost is
unknown. The sandbox and the CLI's polls are stand-ins; no credential of the real host is read."""

import json
from types import SimpleNamespace

import pytest

from deepgym import DeepGym, cli_runtime, screen_runner
from deepgym.cli_codex_login import codex_login
from deepgym.cli_host_login import DUMMY, claude_login
from deepgym.cli_screen import _cost_lines
from deepgym.exceptions import SandboxError
from deepgym.models import MultiTurnEnvironment
from deepgym.screen import ScreenAttempt
from deepgym.screen_batch import Spend
from deepgym.session import LOCAL_IMAGE
from deepgym.traces import load_trace
from tests.agents.conftest import _HOST_VARIABLES
from tests.agents.test_cli_relay_agent import (
    CLAUDE,
    CODEX,
    SECRET,
    _codex_provider,
    _finished,
    _Recorded,
    _session,
)
from tests.cli_relay_stand_ins import json_answer

ENV = MultiTurnEnvironment(task='task', final_verifier_code='print(1)', cli_provider_egress=True)


@pytest.fixture
def host(serve, monkeypatch, tmp_path) -> SimpleNamespace:
    """A host with only a Claude Code login, a stand-in model API that records what reaches it,
    and a screen client whose sandbox is a stand-in."""
    models = serve(json_answer())
    for name in _HOST_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path / 'traces'))
    monkeypatch.setenv('ANTHROPIC_BASE_URL', models.url)
    monkeypatch.setenv('CLAUDE_CODE_OAUTH_TOKEN', SECRET)
    sandbox = _Recorded()
    sandbox.booted_image = lambda: LOCAL_IMAGE  # what a trace's provenance asks the sandbox
    dg = DeepGym(mode='local')
    monkeypatch.setattr(dg, 'session', lambda env: _session(sandbox))
    return SimpleNamespace(dg=dg, sandbox=sandbox, models=models, home=tmp_path)


def _sampling(host: SimpleNamespace, trace_id: str) -> dict:
    return load_trace(host.home / 'traces' / f'{trace_id}.jsonl').provenance.agent.sampling


def test_claude_code_on_a_login_gets_its_upper_limit_and_says_why_its_cost_is_unknown(
    host, monkeypatch
) -> None:
    monkeypatch.setattr(cli_runtime, '_poll', _finished(CLAUDE))
    runner = screen_runner.make_runner(host.dg, 'claude-code', host_relay=True)

    attempt = runner(ENV, 'claude-opus-5-5', 1)

    assert (attempt.score, attempt.passed) == (1.0, True)
    assert host.models.requests == []  # no request of DeepGym's own on the host's login
    files = host.sandbox.files.items()
    (config,) = [json.loads(data) for path, data in files if path.endswith('/request.json')]
    assert config['env']['CLAUDE_CODE_OAUTH_TOKEN'] == DUMMY  # the relay ran the agent
    # Above every model's upper limit, so Claude Code clamps it to the model's own.
    limit = config['env']['CLAUDE_CODE_MAX_OUTPUT_TOKENS']
    assert limit == str(screen_runner._LOGIN_OUTPUT_TOKENS) and int(limit) > 128000
    sampling = _sampling(host, attempt.trace_id)
    assert sampling['max_tokens'] == screen_runner._LOGIN_MAXIMUM
    reason = claude_login().billing  # the login's own reason, as the relay gives it
    assert (attempt.cost_usd, attempt.unknown_cost_reason) == (None, reason)
    assert sampling['cost'] == f'unknown: {reason}'


def test_codex_on_a_provider_that_signs_its_own_calls_says_why_its_cost_is_unknown(
    host, monkeypatch
) -> None:
    _codex_provider(host.home)  # a provider with no key of the host's: it signs its calls
    monkeypatch.setattr(cli_runtime, '_poll', _finished(CODEX))
    runner = screen_runner.make_runner(host.dg, 'codex', host_relay=True)

    attempt = runner(ENV, 'gpt-x', 1)

    reason = codex_login().billing
    assert reason and (attempt.cost_usd, attempt.unknown_cost_reason) == (None, reason)
    assert _sampling(host, attempt.trace_id)['cost'] == f'unknown: {reason}'


@pytest.mark.parametrize('failed', ['once-traced', 'before-its-trace'])
def test_a_failed_attempt_on_a_login_still_says_why_its_cost_is_unknown(
    host, monkeypatch, failed
) -> None:
    traced: list[str] = []

    def fail(*args: object, **kwargs: object) -> None:
        raise SandboxError('stand-in failure')

    def fail_once_traced(session, *args: object, **kwargs: object) -> None:
        session.start()  # the episode's trace has begun
        traced.append(session.trace_id)
        fail()

    if failed == 'once-traced':
        monkeypatch.setattr(screen_runner, 'play_episode', fail_once_traced)
    else:  # its sandbox cannot be made
        monkeypatch.setattr(host.dg, 'session', fail)
    runner = screen_runner.make_runner(host.dg, 'claude-code', host_relay=True)

    attempt = runner(ENV, 'claude-opus-5-5', 1)

    assert attempt.score is None
    assert traced == ([attempt.trace_id] if failed == 'once-traced' else [])  # the path taken
    assert attempt.unknown_cost_reason == claude_login().billing


@pytest.mark.parametrize('priced', [False, True], ids=['login-only', 'with-a-priced-attempt'])
def test_a_screen_on_the_host_login_says_why_its_cost_is_unknown(priced) -> None:
    why = 'A Claude Code login is billed to its plan, not per token'  # the relay's own reason
    spend = Spend()
    login = ScreenAttempt(trace_id='t', score=1.0, passed=True, unknown_cost_reason=why)
    spend.run(lambda *args: login, None, 'm', 1)
    if priced:
        spend.run(lambda *args: login.model_copy(update={'cost_usd': 0.5}), None, 'm', 2)
    summary = spend.summary()  # the screen's summary row
    assert (summary['cost_usd'], summary['unknown_cost_reasons']) == (None, [why])
    (total,) = _cost_lines(summary, priced=priced, max_spend=None)
    assert total.endswith(f'; attempts with no per-token price: {why})')  # not "no --prices file"
    assert ('the others: $0.5' in total) is priced


def test_the_summary_lists_the_reasons_in_one_order() -> None:
    reasons = [f'reason {letter}' for letter in 'jdbhaficeg']  # ten, out of order
    spend = Spend()
    for number, why in enumerate(reasons, 1):
        attempt = ScreenAttempt(trace_id='t', score=1.0, passed=True, unknown_cost_reason=why)
        spend.run(lambda *args, attempt=attempt: attempt, None, 'm', number)
    assert spend.summary()['unknown_cost_reasons'] == sorted(reasons)
