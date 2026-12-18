"""Offline checks for capturing supervised CLI launches and agent session access."""

import base64
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from deepgym import cli_runtime
from deepgym.agents import Budget, ClaudeCodeAgent, CodexAgent, TokenPrices, Usage
from deepgym.agents.versions import SUPPORTED_CLIS
from deepgym.cli_runtime import CliExecution, CliExecutionError, CliRequest, EventObserver
from deepgym.exceptions import DeepGymError, SandboxError
from deepgym.models import Action, MultiTurnEnvironment
from deepgym.sandboxes import ExecResult
from deepgym.session import SandboxBackend, Session
from deepgym.traces import (
    AgentMeta,
    EnvFingerprint,
    Provenance,
    Trace,
    TracedSession,
    TraceMessage,
    export_traces,
    load_trace,
    read_summary,
)
from deepgym.traces.atif import to_atif
from tests.test_sandboxes import _USERS, FakeSandbox


class RecordedBackend(SandboxBackend):
    """Return recorded output without launching a process, sandbox, or provider call."""

    sandbox_id = 'recorded'
    sandbox_lifetime_s = None

    def __init__(self) -> None:
        self.executions = 0
        self.shell_calls: list[tuple[str, float]] = []
        self.failure: Exception | None = None
        self.result = CliExecution(
            events=(
                {
                    'type': 'item.completed',
                    'item': {
                        'id': 'cmd-1',
                        'type': 'command_execution',
                        'command': 'touch already_executed',
                        'aggregated_output': '',
                    },
                },
                {'type': 'turn.completed', 'usage': {'input_tokens': 12, 'output_tokens': 3}},
            ),
            output='recorded CLI stdout',
            exit_code=0,
            cli_version=SUPPORTED_CLIS['openai'].version,
        )

    def check_cli(self, request: CliRequest) -> None:
        """Stand in for a sandbox that hosts every CLI run."""

    def run_cli(self, request: CliRequest, on_event: EventObserver) -> CliExecution:
        self.executions += 1
        for event in self.result.events:
            on_event(event)
        if self.failure:
            raise self.failure
        return self.result.model_copy(update={'first_action': request.first_action})

    def exec(self, command: str, timeout: float, env: dict[str, str] | None = None) -> ExecResult:
        self.shell_calls.append((command, timeout))
        return ExecResult(0, 'shell output')

    def close(self) -> None:
        pass


def make_trace(path: Path, backend: SandboxBackend, **settings: object) -> TracedSession:
    env = MultiTurnEnvironment(
        task='Complete the fixture task', cli_provider_egress=True, **settings
    )
    provenance = Provenance(
        env=EnvFingerprint.of(env),
        agent=AgentMeta(name='codex'),
        provider='recorded',
        deepgym_version='test',
        started_at=datetime.now(timezone.utc),
    )
    return TracedSession(Session(env, backend), env, provenance, path)


def request() -> CliRequest:
    return CliRequest(
        argv=('codex', 'exec', '--json', 'Complete the fixture task'),
        env={'CODEX_API_KEY': 'fixture-key-not-a-secret'},
        provider='openai',
        timeout=30,
        allow_model_credentials=True,
    )


@pytest.mark.parametrize('padding', ['', '\n', ' ', '\r\n'])
def test_a_key_the_model_echoes_never_reaches_the_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, padding: str
) -> None:
    key, workspace = 'sk-fixture-key-not-a-secret', 'wrkspc_fixture'
    monkeypatch.setenv('ANTHROPIC_WORKSPACE_ID', workspace)
    usage = {'input_tokens': 5, 'output_tokens': 4}
    said = [{'type': 'text', 'text': f'The key is {key} in {workspace}'}]
    printed = [{'type': 'tool_result', 'tool_use_id': 't1', 'content': f'KEY={key}'}]
    stream = [
        {'type': 'assistant', 'message': {'id': 'm1', 'content': said, 'usage': usage}},
        {'type': 'user', 'message': {'content': printed}},
        {'type': 'result', 'subtype': 'success', 'result': f'I printed {key}', 'usage': usage},
    ]
    raw = ''.join(json.dumps(event) + '\n' for event in stream) + f'not JSON: {key}\n'
    packet = {
        'data': base64.b64encode(raw.encode()).decode(),
        'status': {'exit_code': 0, 'stop_reason': None},
        'started': True,
    }
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: packet)
    box = FakeSandbox(False, [_USERS])
    with make_trace(tmp_path / 'episode.jsonl', SandboxBackend(box)) as traced:
        # The model says the key without the padding an .env line can leave around it.
        agent = ClaudeCodeAgent(model='m', api_key=key + padding, allow_model_credentials=True)
        result = agent.run(traced, traced.start(), task='Print your key', budget=Budget())

    assert result.termination_reason == 'completed'
    assert result.final_text == 'I printed [REDACTED]'
    recorded = traced.path.read_text()
    assert recorded.count('[REDACTED]') >= 5
    exported = json.dumps(to_atif(load_trace(traced.path))[0])
    for text in (recorded, exported, result.model_dump_json(), repr(agent), *box.commands):
        assert key not in text
        assert workspace not in text


def test_cli_capture_round_trips_nested_events_without_replaying(tmp_path: Path) -> None:
    backend = RecordedBackend()
    received = []
    with make_trace(tmp_path / 'episode.jsonl', backend) as traced:
        traced.start()
        result = traced.run_cli(request(), lambda event: received.append(event))
        assert result == backend.result.model_copy(update={'first_action': True})
        assert traced.done
        assert len(traced.trajectory.steps) == 1
        assert len(traced.trace.steps) == 1
        assert traced.trace.provenance.agent.version == SUPPORTED_CLIS['openai'].version
        assert received == list(result.events)
        assert backend.executions == 1
        assert backend.shell_calls == []
        # Neither the returned process result nor an agent's trajectory can alter the trace.
        result.events[0]['type'] = 'mutated'
        traced.trajectory.steps.clear()
        assert traced.trace.steps[0].action.events[0]['type'] == 'item.completed'
        assert len(traced.trajectory.steps) == 1

    restored = load_trace(traced.path)
    assert restored.provenance.agent.version == SUPPORTED_CLIS['openai'].version
    action = restored.steps[0].action
    assert action.action_type == 'cli'
    assert action.events[0]['item']['command'] == 'touch already_executed'
    assert 'fixture-key-not-a-secret' not in traced.path.read_text()
    document, _ = to_atif(restored)
    agent_steps = [step for step in document['steps'] if step['source'] == 'agent']
    assert len(agent_steps) == 1
    step = agent_steps[0]
    assert len(step['tool_calls']) == 1
    assert step['tool_calls'][0]['function_name'] == 'cli'
    assert 'events' not in step['tool_calls'][0]['arguments']
    assert step['observation']['results'][0]['extra']['cli_events'] == list(action.events)


@pytest.mark.parametrize('cleanup_fails', [False, True])
def test_no_launch_cli_finalization_is_forwarded_without_a_trace_action(
    monkeypatch, tmp_path: Path, cleanup_fails: bool
) -> None:
    backend = RecordedBackend()
    stops = []

    def stop() -> None:
        stops.append('stop')
        if cleanup_fails:
            raise SandboxError('setup population still active')

    monkeypatch.setattr(backend, 'stop_agent', stop)
    with make_trace(tmp_path / 'no-launch.jsonl', backend) as traced:
        initial = traced.start()
        agent = ClaudeCodeAgent(model='m')
        if cleanup_fails:
            with pytest.raises(SandboxError, match='setup population'):
                agent.run(traced, initial, task='task', budget=Budget(max_cost_usd=0))
            assert not traced.score().has_verdict
        else:
            result = agent.run(traced, initial, task='task', budget=Budget(max_cost_usd=0))
            assert result.termination_reason == 'cost_budget'
            assert result.trajectory.final_observation.done
            traced.finalize_cli()
        assert traced.done
        assert traced.trace.steps == ()
        assert backend.executions == 0
    assert stops == ['stop']
    if cleanup_fails:
        restored = load_trace(traced.path)
        assert 'setup population' in restored.error
        assert not restored.has_verdict


def test_cli_usage_is_recorded_as_the_agent_reports_it(tmp_path: Path) -> None:
    prices = TokenPrices(
        input_per_million=3,
        output_per_million=15,
        cache_read_per_million=0.3,
        cache_write_per_million=3.75,
        source='test rates',
    )
    agent = CodexAgent(
        model='m', api_key='fixture-key-not-a-secret', allow_model_credentials=True, prices=prices
    )
    with make_trace(tmp_path / 'cli.jsonl', RecordedBackend()) as traced:
        initial = traced.start()
        result = agent.run(traced, initial, task='task', budget=Budget(max_seconds=60))

    trace = load_trace(traced.path)
    usage = Usage(input_tokens=12, output_tokens=3)  # the fixture's turn.completed usage
    assert result.termination_reason == 'completed'
    # The CLI's one step is recorded before its usage is known: the run's usage is on no step.
    assert [step.usage for step in trace.steps] == [None]
    assert (trace.unattached_usage, trace.unattached_cost_usd) == (usage, result.cost.usd)
    assert (trace.usage, trace.cost_usd) == (result.usage, result.cost.usd)
    assert result.cost.usd == prices.estimate(usage).usd
    assert trace.usage_complete


def _claude_run(*models: str) -> CliExecution:
    """A recorded Claude Code run: one reply by each of *models*, then a clean result."""
    usage = {'input_tokens': 5, 'output_tokens': 4}
    replies = [
        {
            'type': 'assistant',
            'parent_tool_use_id': None,
            'message': {'id': f'message-{number}', 'model': model, 'content': [], 'usage': usage},
        }
        for number, model in enumerate(models)
    ]
    total = {key: value * len(models) for key, value in usage.items()}
    done = {'type': 'result', 'subtype': 'success', 'result': 'done', 'usage': total}
    return CliExecution(
        events=(*replies, done),
        output='',
        exit_code=0,
        cli_version=SUPPORTED_CLIS['anthropic'].version,
    )


def _claude_code(model: str) -> ClaudeCodeAgent:
    return ClaudeCodeAgent(
        model=model, api_key='fixture-key-not-a-secret', allow_model_credentials=True
    )


def test_the_trace_names_the_models_that_answered(tmp_path: Path) -> None:
    backend = RecordedBackend()
    # The provider answers an alias with its dated snapshot: the same model.
    backend.result = _claude_run('claude-opus-5-5-20261101', 'claude-opus-5-5-20261101')
    with make_trace(tmp_path / 'served.jsonl', backend) as traced:
        result = _claude_code('claude-opus-5-5').run(
            traced, traced.start(), task='task', budget=Budget(max_seconds=60)
        )

    assert result.termination_reason == 'completed'
    assert result.served_models == ('claude-opus-5-5-20261101',) * 2
    events = [json.loads(line) for line in traced.path.read_text().splitlines()]
    # Written once, however often the agent reports it.
    assert [event['models'] for event in events if event['event'] == 'served_models'] == [
        ['claude-opus-5-5-20261101']
    ]
    for agent in (
        traced.trace.provenance.agent,
        load_trace(traced.path).provenance.agent,
        read_summary(traced.path).provenance.agent,
    ):
        assert agent.served_models == ('claude-opus-5-5-20261101',)


def test_a_first_reply_from_another_model_leaves_the_trace_without_a_verdict(
    tmp_path: Path,
) -> None:
    backend = RecordedBackend()
    backend.result = _claude_run('claude-haiku-5-5', 'claude-opus-5-5')
    with make_trace(tmp_path / 'mismatch.jsonl', backend) as traced:
        result = _claude_code('claude-opus-5-5').run(
            traced, traced.start(), task='task', budget=Budget(max_seconds=60)
        )
        graded = traced.score()

    detail = 'Requested model claude-opus-5-5, but claude-haiku-5-5 answered'
    assert (result.termination_reason, result.error) == ('model_mismatch', detail)
    assert (graded.has_verdict, graded.error_type) == (False, 'model_mismatch')
    assert graded.output == f'Not graded: {detail}'
    trace = load_trace(traced.path)
    assert trace.provenance.agent.served_models == ('claude-haiku-5-5', 'claude-opus-5-5')
    assert trace.result == graded
    assert not trace.has_verdict
    # Not valid: an export of valid traces leaves it out.
    report = export_traces([trace], 'jsonl', tmp_path / 'valid.jsonl', only_valid=True)
    assert (report.written, report.skipped) == (0, {'no_verdict': 1})
    # A trace from before the field still loads, with no model named.
    before = trace.model_dump(mode='json') | {'schema_version': '1.4'}
    del before['provenance']['agent']['served_models']
    assert Trace.model_validate(before).provenance.agent.served_models == ()


def test_a_later_reply_from_another_model_is_scored(tmp_path: Path) -> None:
    # After the model's own output the agent may have written that line into the CLI's output.
    backend = RecordedBackend()
    backend.result = _claude_run('claude-opus-5-5', 'claude-haiku-5-5', 'claude-opus-5-5')
    with make_trace(tmp_path / 'later.jsonl', backend, final_verifier_code='print(0)') as traced:
        result = _claude_code('claude-opus-5-5').run(
            traced, traced.start(), task='task', budget=Budget(max_seconds=60)
        )
        graded = traced.score()

    detail = 'Requested model claude-opus-5-5, but claude-haiku-5-5 answered'
    assert (result.termination_reason, result.error) == ('error', detail)
    assert graded.has_verdict and load_trace(traced.path).has_verdict


def test_an_error_escaping_a_cli_run_keeps_its_usage_marked_incomplete(
    monkeypatch, tmp_path: Path
) -> None:
    backend = RecordedBackend()
    backend.failure = ValueError('unexpected supervisor reply')  # after the events streamed
    monkeypatch.setattr(backend, 'stop_agent', lambda: None)  # the run never closed cleanly
    agent = CodexAgent(model='m', api_key='fixture-key-not-a-secret', allow_model_credentials=True)
    with make_trace(tmp_path / 'cli-error.jsonl', backend) as traced:
        initial = traced.start()
        with pytest.raises(ValueError, match='unexpected supervisor reply'):
            agent.run(traced, initial, task='task', budget=Budget(max_seconds=60))

    trace = load_trace(traced.path)
    assert trace.steps[0].error == 'ValueError: unexpected supervisor reply'
    # The usage reported before the error is kept; the run never finished, so it may be more.
    assert trace.unattached_usage == Usage(input_tokens=12, output_tokens=3)
    assert trace.usage_complete is False
    assert trace.cost_usd is None


def test_cli_failure_preserves_observed_version_in_persisted_trace(tmp_path: Path) -> None:
    backend = RecordedBackend()
    backend.failure = CliExecutionError('supervision failed', SUPPORTED_CLIS['openai'].version)
    with make_trace(tmp_path / 'failed-version.jsonl', backend) as traced:
        traced.start()
        with pytest.raises(CliExecutionError):
            traced.run_cli(request(), lambda event: None)
    restored = load_trace(traced.path)
    assert restored.provenance.agent.version == SUPPORTED_CLIS['openai'].version


@pytest.mark.parametrize(
    'failure',
    [
        SandboxError('fixture supervision failure'),
        CliExecutionError('fixture cleanup failed', None),
    ],
    ids=['supervision', 'cleanup'],
)
def test_cli_failure_records_the_single_applied_action(
    tmp_path: Path, failure: SandboxError
) -> None:
    backend = RecordedBackend()
    backend.failure = failure
    with make_trace(tmp_path / 'failed.jsonl', backend) as traced:
        traced.start()
        with pytest.raises(type(failure), match=str(failure)):
            traced.run_cli(request(), lambda _: None)
        assert traced.done
    restored = load_trace(traced.path)
    assert len(restored.steps) == 1
    assert restored.steps[0].applied
    assert restored.steps[0].action.action_type == 'cli'
    assert restored.steps[0].action.events == backend.result.events
    assert restored.steps[0].error == f'{type(failure).__name__}: {failure}'
    assert restored.error == restored.steps[0].error  # what ended the episode


def test_cli_capture_rejects_unstarted_and_scored_sessions(tmp_path: Path) -> None:
    backend = RecordedBackend()
    with make_trace(tmp_path / 'blocked.jsonl', backend) as traced:
        with pytest.raises(DeepGymError, match='not running'):
            traced.run_cli(request(), lambda _: None)
        traced.start()
        traced.score()
        with pytest.raises(DeepGymError, match='already scored'):
            traced.run_cli(request(), lambda _: None)
    assert backend.executions == 0


def test_traced_step_forwards_deadline_and_copies_trajectory(tmp_path: Path) -> None:
    backend = RecordedBackend()
    with make_trace(tmp_path / 'step.jsonl', backend) as traced:
        traced.start()
        result = traced.step(Action(action_type='bash', content='echo fixture'), timeout=0.25)
        assert not result.done
        command, timeout = backend.shell_calls[0]
        assert command == 'echo fixture'
        assert 0 < timeout <= 0.25
        assert traced.trace.steps[0].observation.content == 'shell output'
        trajectory = traced.trajectory
        trajectory.steps.clear()
        assert len(traced.trajectory.steps) == 1


def test_cli_events_survive_parquet_exports(tmp_path: Path) -> None:
    parquet = pytest.importorskip('pyarrow.parquet')
    backend = RecordedBackend()
    with make_trace(tmp_path / 'episode.jsonl', backend) as traced:
        traced.start()
        traced.run_cli(request(), lambda _: None)
    original = traced.trace
    export_traces([original], 'parquet', tmp_path / 'trace.parquet')
    (summary,) = parquet.read_table(tmp_path / 'trace.parquet').to_pylist()
    assert json.loads(summary['trace'])['steps'][0]['action']['events'] == list(
        backend.result.events
    )

    # Explicitly supplied transcript messages make this trace eligible for RL export.
    step = original.steps[0].model_copy(
        update={
            'messages': (TraceMessage(role='assistant', content='Run the CLI'),),
        }
    )
    annotated = original.model_copy(update={'steps': (step,)})
    report = export_traces([annotated], 'parquet', tmp_path / 'rl.parquet', rows='rl')
    assert report.written == 1
    (row,) = parquet.read_table(tmp_path / 'rl.parquet').to_pylist()
    events = [json.loads(event) for event in row['steps'][0]['action']['events']]
    assert events == list(backend.result.events)
    assert annotated.steps[0].action.events == backend.result.events
