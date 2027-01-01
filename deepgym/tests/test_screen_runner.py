"""Run real trace and grading paths with fake provider replies and sessions."""

import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import httpx
import pytest

from deepgym import DeepGym, _cli_worker, load_environment, screen_runner
from deepgym.agents import AgentResult, Budget, ClaudeCodeAgent, CodexAgent
from deepgym.agents.providers import OpenAIMaximum
from deepgym.exceptions import SandboxError
from deepgym.models import MultiTurnEnvironment, Observation
from deepgym.traces import Trace, Usage, load_trace
from deepgym.traces.completion import single_turn_prompt
from tests.agents.test_cli import RecordingSession
from tests.sdk_stubs import anthropic_sse, install, openai_sse


def step_times(trace: Trace) -> list[datetime]:
    """When *trace* started, when its one step began and ended, and when the trace finished:
    in that order for a trace recorded as it happened."""
    (step,) = trace.steps
    ended = step.timestamp + timedelta(milliseconds=step.duration_ms)
    return [trace.provenance.started_at, step.timestamp, ended, trace.finished_at]


@pytest.mark.parametrize(
    ('status', 'reason'), [('completed', None), ('incomplete', 'output_limit')]
)
def test_completed_and_cut_off_completions_have_distinct_traced_verdicts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, status: str, reason: str | None
) -> None:
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path))
    env = load_environment('coin_change')
    answer = env.reference_solution
    assert answer
    sent = install(
        monkeypatch,
        'openai',
        200,
        openai_sse(answer, status, 'max_output_tokens' if reason else None),
    )
    runner = screen_runner.make_runner(DeepGym(mode='local'), 'openai-completion')
    outcome = runner(env, 'test', 1)
    assert outcome.reason == reason
    assert outcome.effort == 'ultra'
    assert outcome.score == (1.0 if not reason else 0.0)
    assert outcome.truncated is (reason == 'output_limit')
    stopped = 'Response did not complete: max_output_tokens'
    assert outcome.details == (stopped if reason else None)
    assert outcome.served_models == ('test',)
    trace = load_trace(tmp_path / f'{outcome.trace_id}.jsonl')
    assert trace.steps[0].usage == Usage(input_tokens=10, output_tokens=5)
    assert trace.usage_complete is True
    assert trace.provenance.agent.sampling['effort'] == 'ultra'
    assert (
        json.loads(trace.steps[0].messages[1].content)['output'][0]['content'][0]['text'] == answer
    )
    assert sent[0]['body']['input'] == single_turn_prompt(env)
    assert trace.steps[0].messages[0].content == single_turn_prompt(env)
    assert sent[0]['body']['reasoning'] == {'effort': 'ultra'}
    assert 'max_output_tokens' not in sent[0]['body']
    assert all(v is None for v in sent[0]['timeout'].values())
    # Graded or not, the step begins after the trace starts and ends before it finishes.
    assert step_times(trace) == sorted(step_times(trace))
    assert (trace.steps[0].duration_ms > 0) is (reason is None)  # a grading run takes time


def test_a_completion_step_is_stamped_when_its_grading_begins(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The clock is read before the grading run, not worked out after it: a run that fails
    after a while, with no verdict, still shows when it began."""
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path))
    env = load_environment('coin_change')
    install(monkeypatch, 'openai', 200, openai_sse(env.reference_solution))
    client = DeepGym(mode='local')
    grading: list[datetime] = []

    def fail(*_: object) -> None:
        grading.append(datetime.now(timezone.utc))
        time.sleep(0.002)
        raise SandboxError('failed to boot')

    monkeypatch.setattr(client, 'run', fail)
    outcome = screen_runner.make_runner(client, 'openai-completion')(env, 'test', 1)

    started, began, _, finished = step_times(load_trace(tmp_path / f'{outcome.trace_id}.jsonl'))
    assert outcome.score is None and started <= began <= grading[0] < finished


def test_openai_resolves_only_by_effort_rejection() -> None:
    openai = pytest.importorskip('openai')
    response = httpx.Response(400, request=httpx.Request('POST', 'https://fake.invalid'))
    rejected = openai.BadRequestError(
        'unsupported',
        response=response,
        body={'code': 'unsupported_value', 'param': 'reasoning.effort'},
    )
    create = Mock(side_effect=[rejected, 'first answer', 'second answer'])
    maximum = OpenAIMaximum()
    assert maximum.request(create, model='m') == 'first answer'
    assert maximum.request(create, model='m') == 'second answer'
    assert [c.kwargs['reasoning']['effort'] for c in create.call_args_list] == [
        'ultra',
        'max',
        'max',
    ]
    other = openai.BadRequestError('bad model', response=response, body={'param': 'model'})
    create = Mock(side_effect=other)
    with pytest.raises(openai.BadRequestError):
        OpenAIMaximum().request(create)
    assert create.call_count == 1


def test_provider_metadata_sets_anthropic_real_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    anthropic = pytest.importorskip('anthropic')
    effort = SimpleNamespace(
        supported=True, max=SimpleNamespace(supported=False), xhigh=SimpleNamespace(supported=True)
    )
    info = SimpleNamespace(
        id='resolved-m', max_tokens=333333, capabilities=SimpleNamespace(effort=effort)
    )
    client = MagicMock()
    client.__enter__.return_value.models.retrieve.return_value = info
    constructor = Mock(return_value=client)
    monkeypatch.setattr(anthropic, 'Anthropic', constructor)
    monkeypatch.setenv('ANTHROPIC_WORKSPACE_ID', 'screen-workspace')
    assert screen_runner.anthropic_limits('m') == ('resolved-m', ['xhigh'], 333333, None)
    assert constructor.call_args.kwargs['default_headers']['anthropic-workspace-id'] == (
        'screen-workspace'
    )


def test_attempts_that_start_together_look_the_model_up_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path))
    env = load_environment('coin_change')
    sent = install(monkeypatch, 'anthropic', 200, anthropic_sse(env.reference_solution))
    together = threading.Barrier(4)
    lookups: list[str] = []

    def look_up(model: str) -> tuple[str, list[str], int, None]:
        lookups.append(model)
        try:
            together.wait(timeout=0.5)  # returns at once if every attempt looks it up itself
        except threading.BrokenBarrierError:
            together.reset()
        return 'test', ['max'], 333333, None

    monkeypatch.setattr(screen_runner, 'anthropic_limits', look_up)
    runner = screen_runner.make_runner(DeepGym(mode='local'), 'anthropic-completion')

    with ThreadPoolExecutor(4) as pool:
        attempts = list(pool.map(lambda number: runner(env, 'test', number), range(1, 5)))

    assert [attempt.score for attempt in attempts] == [1, 1, 1, 1]
    assert lookups == ['test']
    asked = [{'role': 'user', 'content': single_turn_prompt(env)}]
    assert [request['body']['messages'] for request in sent] == [asked] * 4


@pytest.mark.parametrize('stop', ['max_tokens', 'model_context_window_exceeded'])
def test_screen_stops_at_the_first_cut_off_api_turn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stop: str
) -> None:
    from tests.agents.test_api import anthropic, stream, text, use
    from tests.http_app import app_env

    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path))
    monkeypatch.setattr(
        screen_runner, 'anthropic_limits', lambda _: ('test', ['max'], 333333, None)
    )
    sent = anthropic(monkeypatch, stream(text('partial'), stop=stop), stream(use('done', {})))
    runner = screen_runner.make_runner(DeepGym(mode='local'), 'anthropic-tool')
    outcome = runner(
        app_env('http://127.0.0.1:1', final_verifier_code='print(\'{"score":1.0,"passed":true}\')'),
        'test',
        1,
    )
    assert len(sent) == 1 and sent[0]['body']['max_tokens'] == 333333
    assert outcome.reason == 'output_limit' and outcome.score == 0.0
    assert outcome.truncated and outcome.passed is False
    assert outcome.served_models == ('test',)
    raw = load_trace(tmp_path / f'{outcome.trace_id}.jsonl').result
    assert raw.truncated and raw.score == 1.0


def test_session_setup_failure_keeps_a_trace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path))
    client = DeepGym(mode='local')
    env = MultiTurnEnvironment(task='hello', final_verifier_code='return 1', max_steps=None)
    monkeypatch.setattr(client, 'session', Mock(side_effect=SandboxError('failed to boot')))
    outcome = screen_runner.make_runner(client, 'openai-tool')(env, 'fake-model', 1)
    assert outcome.score is None and outcome.reason == 'sandbox_error'
    assert outcome.effort is None  # Which level is this model's highest was not asked yet.
    trace = load_trace(tmp_path / f'{outcome.trace_id}.jsonl')
    assert trace.error == 'failed to boot' and trace.result and not trace.result.has_verdict


def test_session_attempt_runs_a_fake_harness_to_completion_without_a_budget(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from deepgym.models import Action

    class Finish:
        def run(self, session, initial, *, task, budget):
            assert budget == Budget(max_seconds=None, max_turns=None, stop_on_output_limit=True)
            session.step(Action(action_type='done'))
            return AgentResult(
                trajectory=session.trajectory,
                termination_reason='completed',
                served_models=('test', 'test'),
            )

    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path))
    monkeypatch.setattr(screen_runner, 'session_agent', lambda *args, **kwargs: Finish())
    env = MultiTurnEnvironment(
        task='Finish', final_verifier_code='print(\'{"score":1.0,"passed":true}\')', max_steps=None
    )
    runner = screen_runner.make_runner(DeepGym(mode='local'), 'openai-tool')
    outcome = runner(env, 'test', 1)
    assert outcome.score == 1 and outcome.served_models == ('test', 'test')
    trace = load_trace(tmp_path / f'{outcome.trace_id}.jsonl')
    assert trace.result.passed and trace.steps[0].action.action_type == 'done'


def test_uncapped_cli_lease_expires_only_when_its_host_stops(tmp_path: Path) -> None:
    request = tmp_path / 'request.json'
    request.touch()
    assert _cli_worker._stop_reason(tmp_path, math.inf) is None
    past = time.time() - 121
    os.utime(request, (past, past))
    assert _cli_worker._stop_reason(tmp_path, math.inf) == 'provider_error'


@pytest.mark.parametrize(('kind', 'name'), [(CodexAgent, 'codex'), (ClaudeCodeAgent, 'claude')])
def test_cli_attempts_reach_supervision_without_an_inference_deadline(
    kind: type, name: str
) -> None:
    session = RecordingSession(name)
    kwargs = (
        {'anthropic_output_tokens': 222222, 'anthropic_effort': 'xhigh'} if name == 'claude' else {}
    )
    agent = kind(
        model='test', api_key='fake', allow_model_credentials=True, maximum_effort=True, **kwargs
    )
    result = agent.run(
        session,
        Observation(content='', step=0),
        task='test',
        budget=Budget(max_turns=None, max_seconds=None),
    )
    assert result.termination_reason == 'completed'
    (request,) = session.requests
    assert request.timeout is None
    assert request.codex_maximum_effort == (name == 'codex')
    if name == 'claude':
        assert request.anthropic_output_tokens == 222222
        assert request.argv[request.argv.index('--effort') + 1] == 'xhigh'


def test_codex_catalogue_selection_is_keyless_and_model_specific(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = {
        'models': [
            {
                'slug': 'm',
                'supported_reasoning_levels': [
                    {'effort': 'low'},
                    {'effort': 'max'},
                    {'effort': 'ultra'},
                ],
            }
        ]
    }
    read = Mock(return_value=json.dumps(catalog).encode())
    monkeypatch.setattr(_cli_worker.subprocess, 'check_output', read)
    request = {
        'argv': ['codex', 'exec', '--model', 'm', '--', 'task'],
        'prefix': ['drop-uid'],
        'cwd': '/work',
        'version_env': {'PATH': '/usr/bin'},
    }
    # `ultra` is Codex's proactive delegation mode, whose requests can ask for less than `max`.
    assert _cli_worker._codex_maximum(request) == 'max'
    assert request['argv'][-4:] == ['--effort', 'max', '--', 'task']
    assert read.call_args.args[0] == ['drop-uid', 'codex', 'debug', 'models', '--bundled']
    assert read.call_args.kwargs['env'] == {'PATH': '/usr/bin'}
