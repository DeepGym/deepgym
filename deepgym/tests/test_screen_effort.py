"""``deepgym screen --effort``: the level reaches each agent's model, and the report, the trace and
the last line say it. Without it each model is asked for its highest, as before."""

from __future__ import annotations

import json
import os
import socketserver
import threading
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from deepgym import DeepGym, load_environment, screen_effort, screen_runner
from deepgym.agents import AgentResult
from deepgym.agents.providers import OpenAIMaximum
from deepgym.models import Action, MultiTurnEnvironment
from deepgym.traces import load_trace
from tests.agents.test_cli_relay_agent import CLAUDE, _finished
from tests.claude_answers import answer, given, own_claude, started
from tests.sdk_stubs import FAKE_KEY, anthropic_sse, install, openai_sse
from tests.test_factory import _cli
from tests.test_screen_host_login import ENV, _sampling
from tests.test_screen_host_login import host as relayed_host  # noqa: F401
from tests.test_screen_own_claude import SOLVES, screen, the_trace
from tests.test_screen_own_claude import host as own_host  # noqa: F401


def _header() -> dict:
    return json.loads(Path('screen.jsonl').read_text(encoding='utf-8').splitlines()[0])


@pytest.mark.parametrize(
    ('option', 'asked', 'in_header', 'by'),
    [
        (('--effort', 'high'), 'high', 'high', 'haiku at effort high'),
        ((), 'max', 'maximum', 'haiku'),
    ],
    ids=['given', 'not-given'],
)
def test_the_own_claude_code_is_asked_at_that_level(
    option: tuple[str, ...],
    asked: str,
    in_header: str,
    by: str,
    own_host: Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    own_claude(own_host, [*started(), *answer(SOLVES)])

    _, (row,), _ = screen('fizzbuzz', '--attempts', '1', *option)

    ((run,), (attempt,)) = given(own_host), row['attempts']
    assert run['argv'].count('--effort') == 1
    assert run['argv'][run['argv'].index('--effort') + 1] == asked
    assert _header()['sampling'] == {'effort': in_header, 'output': 'provider maximum'}
    assert attempt['effort'] == the_trace().provenance.agent.sampling['effort'] == asked
    assert f'Difficulty, going by {by}: easy. ' in capsys.readouterr().out


@pytest.mark.parametrize(
    ('provider', 'reply', 'sent_as'),
    [('anthropic', anthropic_sse, 'output_config'), ('openai', openai_sse, 'reasoning')],
)
def test_a_provider_is_asked_once_and_at_that_level(
    provider: str, reply, sent_as: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path))
    monkeypatch.setattr(screen_runner, '_anthropic_maximum', lambda _: ('test', 'max', 333333))
    env = load_environment('coin_change')
    sent = install(monkeypatch, provider, 200, reply(env.reference_solution))
    dg = DeepGym(mode='local')

    attempt = screen_runner.make_runner(dg, f'{provider}-completion', effort='low')(env, 'test', 1)

    (request,) = sent
    assert request['body'][sent_as]['effort'] == 'low'
    trace = load_trace(tmp_path / f'{attempt.trace_id}.jsonl')
    assert attempt.effort == trace.provenance.agent.sampling['effort'] == 'low'


@pytest.mark.parametrize('effort', ['medium', None], ids=['given', 'not-given'])
@pytest.mark.parametrize(
    'kind', ['anthropic-tool', 'openai-tool', 'anthropic-computer', 'openai-computer']
)
def test_an_agent_of_a_session_works_at_that_level(
    kind: str, effort: str | None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path))
    monkeypatch.setattr(screen_runner, '_anthropic_maximum', lambda _: ('test', 'max', 333333))
    levels = []
    make = screen_runner.session_agent

    def ends_at_once(*args, **kwargs):
        agent = make(*args, **kwargs)

        def run(session, *_, **__) -> AgentResult:
            levels.append(agent.effort)
            session.step(Action(action_type='done'))
            return AgentResult(trajectory=session.trajectory, termination_reason='completed')

        agent.run = run
        return agent

    monkeypatch.setattr(screen_runner, 'session_agent', ends_at_once)
    env = MultiTurnEnvironment(
        task='Finish', final_verifier_code='print(\'{"score":1.0,"passed":true}\')'
    )

    attempt = screen_runner.make_runner(DeepGym(mode='local'), kind, effort=effort)(env, 'test', 1)

    trace = load_trace(tmp_path / f'{attempt.trace_id}.jsonl')
    (asked,) = levels
    recorded = [attempt.effort, trace.provenance.agent.sampling['effort']]
    if kind.startswith('openai'):  # Without the option it finds the highest one as it asks.
        assert isinstance(asked, OpenAIMaximum) and asked.only == effort
        assert recorded == [effort, effort or 'maximum']
    else:
        assert [asked, *recorded] == [effort or 'max'] * 3


@pytest.mark.parametrize('looked_up', [None, ('claude-opus-5-5', 'max', 128000)])
@pytest.mark.parametrize(('effort', 'asked'), [('high', 'high'), (None, 'max')])
def test_claude_code_in_a_sandbox_works_at_that_level_on_a_login_too(
    effort: str | None,
    asked: str,
    looked_up: tuple[str, str, int] | None,
    relayed_host: SimpleNamespace,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """To a key, Anthropic says which levels its model has."""
    monkeypatch.setattr(screen_runner, '_anthropic_maximum', lambda *_, **__: looked_up)
    monkeypatch.setattr('deepgym.cli_runtime._poll', _finished(CLAUDE))
    runner = screen_runner.make_runner(
        relayed_host.dg, 'claude-code', host_relay=True, effort=effort
    )

    attempt = runner(ENV, 'claude-opus-5-5', 1)

    files = relayed_host.sandbox.files.items()
    (config,) = [json.loads(data) for path, data in files if path.endswith('/request.json')]
    assert config['argv'][config['argv'].index('--effort') + 1] == asked
    sampling = _sampling(relayed_host, attempt.trace_id)
    known = asked if looked_up else effort
    assert (attempt.effort, sampling['effort']) == (known, known or 'maximum')


@pytest.mark.parametrize('agent', ['anthropic-completion', 'claude-code'])
def test_a_level_that_the_model_lacks_stops_the_screen_before_its_first_attempt(
    agent: str,
    serve,
    bare_host: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Anthropic tells a key which ones there are, also the one that the own Claude Code uses."""
    pytest.importorskip('anthropic')
    levels = {name: {'supported': name != 'xhigh'} for name in ('low', 'high', 'xhigh', 'max')}
    info = {
        **{'type': 'model', 'id': 'claude-x', 'display_name': 'X', 'max_tokens': 128000},
        'created_at': '2026-01-01T00:00:00Z',
        'capabilities': {'effort': {'supported': True, **levels}},
    }

    def respond(handler: socketserver.StreamRequestHandler) -> None:
        body = json.dumps(info).encode()
        head = b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n'
        handler.wfile.write(head % len(body) + body)

    models = serve(respond)
    own_claude(bare_host, answer(SOLVES))
    monkeypatch.setenv('PATH', f'{bare_host}{os.pathsep}{os.environ["PATH"]}')
    monkeypatch.chdir(bare_host)
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'k-123')
    monkeypatch.setenv('ANTHROPIC_BASE_URL', models.url)
    asks = ('--agent', agent, '--model', 'claude-x', '--effort', 'xhigh')

    code = _cli('screen', 'fizzbuzz', *asks, '--mode', 'local', '--allow-local-exec')

    assert (code, Path('screen.jsonl').exists()) == (2, False)
    said = capsys.readouterr().err.splitlines()[-1]
    assert said == 'Error: claude-x has no effort xhigh. It has max, high, low'
    (asked,) = models.requests
    assert asked.startswith(b'GET /v1/models/claude-x')


@pytest.mark.parametrize('found', [None, ValueError('No model claude-x')])
def test_what_anthropic_does_not_tell_is_left_to_the_attempts(
    found: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    lookup = Mock(side_effect=[found])
    monkeypatch.setattr(screen_effort, 'anthropic_limits', lookup)
    args = Namespace(effort='xhigh', host_relay=False, allow_model_credentials=False)

    screen_effort.check_effort(args, {'t': ENV}, {'claude-x': 'anthropic-tool', 'x': 'openai-tool'})

    lookup.assert_called_once_with('claude-x', False, within_s=10)


def test_any_level_that_the_model_has_will_do(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the option it is the highest, and nobody is asked beforehand."""
    lookup = Mock(return_value=('claude-x', ['max', 'high', 'low'], 128000))
    for module in (screen_effort, screen_runner):
        monkeypatch.setattr(module, 'anthropic_limits', lookup)

    for effort in ('low', None):
        args = Namespace(effort=effort, host_relay=False, allow_model_credentials=False)
        screen_effort.check_effort(args, {'t': ENV}, {'claude-x': 'anthropic-tool'})

    lookup.assert_called_once()
    assert screen_runner._anthropic_maximum('claude-x') == ('claude-x', 'max', 128000)


@pytest.mark.parametrize('kind', ['anthropic-tool', 'claude-code'])
def test_a_screen_goes_on_without_an_answer_that_takes_long(
    kind: str,
    serve,
    bare_host: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Also with the host's own Claude Code, whose key and way to the API are then used."""
    pytest.importorskip('anthropic')
    over, waited = threading.Event(), []
    models = serve(lambda _: waited.append(over.wait(20)))
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'k-123')
    monkeypatch.setenv('ANTHROPIC_BASE_URL', models.url)
    monkeypatch.setattr(screen_effort, '_LOOK_S', 0.2)
    args = Namespace(effort='high', host_relay=False, allow_model_credentials=False)

    screen_effort.check_effort(args, {'t': ENV}, {'claude-x': kind})

    assert waited == []  # Nobody has answered it yet.
    over.set()
    assert len(models.requests) == 1


@pytest.mark.parametrize(
    ('gyms', 'option', 'own'),
    [
        (['one'], None, True),
        (['session'], None, True),
        (['session'], 'host_relay', True),
        (['session'], 'allow_model_credentials', False),  # The CLI there gets the terminal's key.
        (['one', 'session'], 'allow_model_credentials', False),
    ],
    ids=['one-answer', 'session', 'relayed', 'in-the-sandbox', 'one-of-two-there'],
)
def test_claude_codes_model_is_looked_up_with_the_key_that_it_uses(
    gyms: list[str], option: str | None, own: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    envs = {'one': load_environment('fizzbuzz'), 'session': ENV}
    lookup = Mock(return_value=None)
    monkeypatch.setattr(screen_effort, 'anthropic_limits', lookup)
    options = dict.fromkeys(('host_relay', 'allow_model_credentials'), False)
    args = Namespace(effort='high', **{**options, **({option: True} if option else {})})

    tasks = {name: envs[name] for name in gyms}
    screen_effort.check_effort(args, tasks, {'claude-x': 'claude-code'})

    lookup.assert_called_once_with('claude-x', own, within_s=10)


def test_a_level_that_openai_refuses_is_no_verdict_and_the_end_says_why(
    bare_host: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    why = "Unsupported value: 'max' is not supported with the 'gpt-x' model."
    install(monkeypatch, 'openai', 400, json.dumps({'error': {'message': why}}).encode())
    monkeypatch.chdir(bare_host)
    monkeypatch.setenv('OPENAI_API_KEY', FAKE_KEY)
    asks = ('--agent', 'openai-completion', '--model', 'gpt-x', '--effort', 'max')

    code = _cli('screen', 'fizzbuzz', *asks, '--mode', 'local', '--allow-local-exec')

    said = capsys.readouterr().err.splitlines()[-1]
    assert (code, said.startswith('No verdict in ')) == (2, True)
    assert said.endswith(f' attempts: OpenAI BadRequestError 400: {why}')
