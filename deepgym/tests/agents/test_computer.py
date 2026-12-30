"""Test actual provider loops with in-memory SDK responses and Session stepping."""

import json
from datetime import datetime, timezone

import pytest

from deepgym.agents.actions import anthropic_actions, openai_actions
from deepgym.agents.base import Budget, BudgetTracker, Cost, TokenPrices, Usage, apply_action
from deepgym.agents.computer import AnthropicComputerAgent, OpenAIComputerAgent
from deepgym.agents.providers import ANTHROPIC_MAX_TOKENS
from deepgym.exceptions import DeepGymError
from deepgym.models import Action, MultiTurnEnvironment, Observation, Trajectory
from deepgym.session import StepResult
from deepgym.traces import AgentMeta, EnvFingerprint, Provenance, TracedSession, load_trace
from tests.sdk_stubs import BLOCK_CODES, transport

HUGE = 10**400  # more than a float can hold


@pytest.mark.parametrize(
    'name,data,kind',
    [
        ('screenshot', {}, 'screenshot'),
        ('left_click', {'coordinate': [2, 3]}, 'click'),
        ('right_click', {'coordinate': [2, 3]}, 'right_click'),
        ('double_click', {'coordinate': [2, 3]}, 'double_click'),
        ('mouse_move', {'coordinate': [2, 3]}, 'move'),
        ('left_click_drag', {'start_coordinate': [1, 1], 'coordinate': [2, 3]}, 'drag'),
        ('scroll', {'coordinate': [2, 3], 'scroll_direction': 'down'}, 'scroll'),
        ('type', {'text': 'hello'}, 'type'),
        ('key', {'text': 'Control+Return'}, 'key'),
        ('wait', {'duration': 1.5}, 'wait'),
    ],
)
def test_anthropic_mapping(name, data, kind):
    assert anthropic_actions(name, data)[0].action_type == kind


@pytest.mark.parametrize(
    'name,data',
    [
        ('middle_click', {'coordinate': [1, 2]}),
        ('left_mouse_down', {}),
        ('left_mouse_up', {}),
        ('cursor_position', {}),
        ('hold_key', {'text': 'a'}),
        ('zoom', {}),
        ('triple_click', {'coordinate': [1, 2]}),
        ('left_click', {}),
        ('left_click', {'coordinate': [1, 2], 'text': 'shift'}),
        ('left_click', {'coordinate': [1.5, 2]}),
        ('left_click', {'coordinate': [True, 2]}),
        ('scroll', {'coordinate': [1, 2], 'scroll_direction': 'down', 'scroll_amount': 100}),
        ('key', {'text': 'a', 'repeat': 0}),
        ('key', {'text': 'ctrl++a'}),
        ('wait', {'duration': float('nan')}),
        ('unknown', {}),
        ('left_click', [1, 2]),
        ('computer', 5),
        ('screenshot', 'now'),
        ('left_click', {'coordinate': [HUGE, 2]}),
        ('left_click', {'coordinate': [2**63, 2]}),
        ('left_click', {'coordinate': [float('nan'), 2]}),
        ('scroll', {'coordinate': [1, 2], 'scroll_direction': 'down', 'scroll_amount': HUGE}),
        ('key', {'text': 'a', 'repeat': HUGE}),
        ('wait', {'duration': HUGE}),
        ('wait', {'duration': float('inf')}),
    ],
)
def test_anthropic_rejects_without_changing_meaning(name, data):
    with pytest.raises(ValueError):
        anthropic_actions(name, data)


@pytest.mark.parametrize(
    'data,kind',
    [
        ({'type': 'click', 'x': 2, 'y': 3, 'button': 'left'}, 'click'),
        ({'type': 'click', 'x': 2, 'y': 3, 'button': 'right'}, 'right_click'),
        ({'type': 'double_click', 'x': 2, 'y': 3}, 'double_click'),
        ({'type': 'move', 'x': 2, 'y': 3}, 'move'),
        ({'type': 'drag', 'path': [{'x': 1, 'y': 2}, {'x': 3, 'y': 4}]}, 'drag'),
        ({'type': 'scroll', 'x': 2, 'y': 3, 'scroll_y': -200}, 'scroll'),
        ({'type': 'scroll', 'x': 2, 'y': 3, 'scroll_x': 200}, 'scroll'),
        ({'type': 'type', 'text': 'hello'}, 'type'),
        ({'type': 'keypress', 'keys': ['CTRL', 'A']}, 'key'),
        ({'type': 'wait'}, 'wait'),
        ({'type': 'screenshot'}, 'screenshot'),
    ],
)
def test_openai_mapping(data, kind):
    assert openai_actions(data)[0].action_type == kind


@pytest.mark.parametrize(
    'data',
    [
        {'type': 'click', 'x': 1, 'y': 2, 'button': 'middle'},
        {'type': 'click', 'x': 1, 'y': 2, 'keys': ['shift']},
        {'type': 'scroll', 'x': 1, 'y': 2, 'scroll_x': 10, 'scroll_y': 20},
        {'type': 'drag', 'path': [{'x': 1, 'y': 2}] * 3},
        {'type': 'keypress', 'keys': []},
        {'type': 'unknown'},
        {'type': 'click', 'x': 1, 'y': HUGE},
        {'type': 'scroll', 'x': 1, 'y': 2, 'scroll_y': -HUGE},
        5,
        ['click', 1, 2],
    ],
)
def test_openai_rejects_unsupported(data):
    with pytest.raises(ValueError):
        openai_actions(data)


class FakeSession:
    def __init__(self, max_steps: int | None = None):
        self.max_steps = max_steps
        self.done = False
        self.trajectory = Trajectory()
        self.observation = Observation(content='', step=0, screenshot='aW1hZ2U=')
        self.abandoned: list[tuple[str, str]] = []
        self.timeouts: list[float | None] = []
        self.truncated = False
        self.looked_s = 0.0

    def abandon(self, error_type: str, detail: str) -> None:
        self.abandoned.append((error_type, detail))
        self.done = True

    def cut_short(self) -> None:
        self.truncated = True

    def reply(self, text: str, *, recorded: str | None = None) -> None:
        self.final_reply = text

    def step(self, action: Action, *, timeout=None):
        assert timeout is None or timeout > 0  # None: the budget has no time limit
        self.timeouts.append(timeout)
        self.trajectory.steps.append((self.observation, action))
        step = self.observation.step + 1
        self.done = self.max_steps is not None and step >= self.max_steps
        self.observation = self.observation.model_copy(
            update={
                'step': step,
                'done': self.done,
                'screenshot': f'image-{step}',
            }
        )
        self.trajectory.step_rewards.append(0)
        self.trajectory.final_observation = self.observation
        return StepResult(self.observation, 0, self.done)


def anthropic_response(content, **kwargs):
    calls = any(part.get('type') == 'tool_use' for part in content)
    return {
        'usage': {'input_tokens': 100, 'output_tokens': 10},
        'content': content,
        'stop_reason': 'tool_use' if calls else 'end_turn',
        **kwargs,
    }


def openai_response(output, **kwargs):
    return {
        'id': 'response-1',
        'usage': {
            'input_tokens': 100,
            'output_tokens': 10,
            'input_tokens_details': {'cached_tokens': 20},
        },
        'output': output,
        'status': 'completed',
        **kwargs,
    }


class _Startable(FakeSession):
    """A FakeSession a TracedSession can start and close."""

    def start(self) -> Observation:
        return self.observation

    def close(self) -> None:
        pass


def _traced(path, max_steps: int | None = None) -> TracedSession:
    """A TracedSession over a fake desktop session, written to *path*."""
    env = MultiTurnEnvironment(task='Do it')
    provenance = Provenance(
        env=EnvFingerprint.of(env),
        agent=AgentMeta(name='computer', model='test-model'),
        provider='fake',
        deepgym_version='test',
        started_at=datetime.now(timezone.utc),
    )
    return TracedSession(_Startable(max_steps), env, provenance, path)


PRICES = TokenPrices(
    input_per_million=3,
    output_per_million=15,
    cache_read_per_million=0.3,
    cache_write_per_million=3.75,
    source='test rates',
)
# One reply acting twice, then a closing answer: each provider's responses, the agent, and
# the usage each response reports.
CLOSING = {
    'anthropic': (
        [
            anthropic_response(
                [
                    {
                        'type': 'tool_use',
                        'id': 'c1',
                        'name': 'left_click',
                        'input': {'coordinate': [1, 2]},
                    },
                    {'type': 'tool_use', 'id': 'c2', 'name': 'type', 'input': {'text': 'hi'}},
                ]
            ),
            anthropic_response([{'type': 'text', 'text': 'Finished'}]),
        ],
        AnthropicComputerAgent,
        Usage(input_tokens=100, output_tokens=10),
    ),
    'openai': (
        [
            openai_response(
                [
                    {
                        'type': 'computer_call',
                        'call_id': 'c1',
                        'actions': [
                            {'type': 'click', 'x': 1, 'y': 2, 'button': 'left'},
                            {'type': 'type', 'text': 'hi'},
                        ],
                    }
                ]
            ),
            openai_response(
                [{'type': 'message', 'content': [{'type': 'output_text', 'text': 'Finished'}]}]
            ),
        ],
        OpenAIComputerAgent,
        Usage(input_tokens=80, output_tokens=10, cache_read_tokens=20),
    ),
}


@pytest.mark.parametrize('provider', sorted(CLOSING))
def test_traced_usage_totals_are_the_agents_after_a_closing_answer(sdk, tmp_path, provider):
    responses, agent, reply = CLOSING[provider]
    sdk(provider, responses)
    with _traced(tmp_path / 't.jsonl') as tr:
        result = agent('test-model', PRICES).run(tr, tr.start(), task='Do it', budget=Budget())

    trace = load_trace(tmp_path / 't.jsonl')
    cost = PRICES.estimate(reply).usd
    assert result.termination_reason == 'completed'
    assert [step.action.action_type for step in trace.steps] == ['click', 'type']
    assert [(step.usage, step.cost_usd) for step in trace.steps] == [(reply, cost), (None, None)]
    # The closing answer took no action: it is recorded outside any step, and counted.
    assert (trace.unattached_usage, trace.unattached_cost_usd) == (reply, cost)
    assert trace.usage == result.usage == reply + reply
    assert trace.cost_usd == result.cost.usd


def test_traced_cost_matches_the_agents_up_to_float_rounding(sdk, tmp_path):
    prices = PRICES.model_copy(update={'input_per_million': 100_000, 'output_per_million': 0})
    click = {'type': 'tool_use', 'id': 'c1', 'name': 'left_click', 'input': {'coordinate': [1, 2]}}
    # Responses costing $0.1, $0.2 and $0.3: the agent adds them one by one and gets
    # 0.6000000000000001; the trace sums them exactly.
    sdk(
        'anthropic',
        [
            anthropic_response([click], usage={'input_tokens': 1, 'output_tokens': 0}),
            anthropic_response([click], usage={'input_tokens': 2, 'output_tokens': 0}),
            anthropic_response(
                [{'type': 'text', 'text': 'Finished'}],
                usage={'input_tokens': 3, 'output_tokens': 0},
            ),
        ],
    )
    with _traced(tmp_path / 't.jsonl') as tr:
        result = AnthropicComputerAgent('m', prices).run(
            tr, tr.start(), task='Do it', budget=Budget()
        )

    trace = load_trace(tmp_path / 't.jsonl')
    assert [step.cost_usd for step in trace.steps] == [0.1, 0.2]
    assert trace.unattached_cost_usd == 0.3
    assert trace.cost_usd == pytest.approx(result.cost.usd)
    assert trace.usage == result.usage == Usage(input_tokens=6)


def test_usage_held_when_an_uncaught_error_ends_the_run_is_recorded(sdk, tmp_path):
    thinking = anthropic_response([{'type': 'text', 'text': 'Thinking'}], stop_reason='max_tokens')
    sdk('anthropic', [thinking, OSError('disk full')])  # the second call fails uncaught

    with pytest.raises(OSError, match='disk full'), _traced(tmp_path / 't.jsonl') as tr:
        AnthropicComputerAgent('m', PRICES).run(tr, tr.start(), task='Do it', budget=Budget())

    trace = load_trace(tmp_path / 't.jsonl')
    reply = Usage(input_tokens=100, output_tokens=10)
    assert trace.steps == () and 'disk full' in trace.error
    assert (trace.unattached_usage, trace.unattached_cost_usd) == (
        reply,
        PRICES.estimate(reply).usd,
    )
    # The request in flight when the error escaped reported nothing.
    assert trace.usage_complete is False
    assert (trace.usage, trace.cost_usd) == (reply, None)


def test_held_usage_never_raises_on_a_closed_trace(tmp_path, caplog):
    tracker = BudgetTracker(Budget())
    with _traced(tmp_path / 't.jsonl') as tr:
        tr.start()
    tracker.add_usage(Usage(input_tokens=5), Cost(usd=0.1, provenance='a'))

    result = tracker.result(tr, 'completed')
    tracker.record_unattached(tr)  # nothing held any more: a no-op

    assert result.usage == Usage(input_tokens=5)
    # Logged once: the second call had nothing to record, so it never reached the trace.
    assert caplog.text.count('closed before its last messages and usage were recorded') == 1
    assert load_trace(tmp_path / 't.jsonl').unattached_usage is None


def test_usage_a_refused_step_did_not_record_stays_held(tmp_path):
    tracker = BudgetTracker(Budget())
    usage = Usage(input_tokens=5)
    with _traced(tmp_path / 't.jsonl', max_steps=1) as tr:
        tr.start()
        apply_action(tr, Action(action_type='screenshot'), tracker)  # the episode ends
        tracker.add_usage(usage, Cost(usd=0.1, provenance='a'))
        with pytest.raises(DeepGymError, match='not running'):
            apply_action(tr, Action(action_type='screenshot'), tracker)

        assert tracker.take_unrecorded() == (usage, 0.1, True)


def test_anthropic_real_loop_tracks_actions_and_usage(sdk):
    client = sdk(
        'anthropic',
        [
            anthropic_response(
                [
                    {
                        'type': 'tool_use',
                        'id': 'call-1',
                        'name': 'left_click',
                        'input': {'coordinate': [10, 20]},
                    }
                ]
            ),
            anthropic_response([{'type': 'text', 'text': 'Finished'}]),
        ],
    )
    session = FakeSession()
    result = AnthropicComputerAgent('test-model').run(
        session, session.observation, task='Do it', budget=Budget(max_seconds=300)
    )
    assert result.termination_reason == 'completed'
    assert result.final_text == 'Finished'
    assert result.turns == 2
    assert result.usage.input_tokens == 200
    assert result.cost.usd is None
    assert [action.action_type for _, action in result.trajectory.steps] == ['click']
    assert client.closed
    assert 0 < client.requests[0]['timeout'] <= 300
    assert len(session.timeouts) == 1 and 0 < session.timeouts[0] <= 300


def test_anthropic_bad_action_skips_rest_of_batch_and_reports_error(sdk):
    client = sdk(
        'anthropic',
        [
            anthropic_response(
                [
                    {'type': 'tool_use', 'id': 'bad', 'name': 'hold_key', 'input': {'text': 'a'}},
                    {
                        'type': 'tool_use',
                        'id': 'next',
                        'name': 'type',
                        'input': {'text': 'must not type'},
                    },
                ]
            ),
            anthropic_response([]),
        ],
    )
    session = FakeSession()
    result = AnthropicComputerAgent('test').run(
        session, session.observation, task='Task', budget=Budget()
    )
    assert [a.action_type for _, a in result.trajectory.steps] == ['screenshot']
    content = client.requests[1]['messages'][-2]['content']
    results = [item for item in content if item['type'] == 'tool_result']
    assert all(item['is_error'] and isinstance(item['content'], str) for item in results)
    assert content[-1]['type'] == 'image'


def test_openai_real_loop_preserves_response_chain(sdk):
    client = sdk(
        'openai',
        [
            openai_response(
                [
                    {
                        'type': 'computer_call',
                        'call_id': 'call-1',
                        'actions': [
                            {'type': 'click', 'x': 5, 'y': 6, 'button': 'left'},
                            {'type': 'type', 'text': 'hello'},
                        ],
                    }
                ]
            ),
            openai_response(
                [{'type': 'message', 'content': [{'type': 'output_text', 'text': 'Finished'}]}]
            ),
        ],
    )
    session = FakeSession()
    result = OpenAIComputerAgent('test').run(
        session, session.observation, task='Do it', budget=Budget()
    )
    assert result.termination_reason == 'completed'
    assert result.usage.input_tokens == 160
    assert result.usage.cache_read_tokens == 40
    assert [a.action_type for _, a in result.trajectory.steps] == ['click', 'type']
    assert client.requests[1]['previous_response_id'] == 'response-1'
    assert client.requests[1]['input'][0]['call_id'] == 'call-1'


def test_openai_safety_checks_block_all_actions(sdk):
    sdk(
        'openai',
        [
            openai_response(
                [
                    {
                        'type': 'computer_call',
                        'call_id': 'call-1',
                        'pending_safety_checks': [
                            {'id': 'check-1', 'code': 'malicious_instructions'}
                        ],
                        'action': {'type': 'click', 'x': 5, 'y': 6},
                    }
                ]
            )
        ],
    )
    session = FakeSession()
    result = OpenAIComputerAgent('test').run(
        session, session.observation, task='Do it', budget=Budget()
    )
    assert result.termination_reason == 'safety_check'
    assert result.trajectory.steps == []


def test_anthropic_output_limit_continues_within_turn_budget(sdk):
    client = sdk('anthropic', [anthropic_response([], stop_reason='max_tokens')])
    session = FakeSession()
    result = AnthropicComputerAgent('test').run(
        session, session.observation, task='Task', budget=Budget(max_turns=1)
    )
    assert result.termination_reason == 'turn_budget'
    assert len(client.requests) == 1


CLICK = {'type': 'computer_call', 'call_id': 'call', 'action': {'type': 'click', 'x': 1, 'y': 2}}


@pytest.mark.parametrize(
    ('stop', 'termination'),
    [('model_context_window_exceeded', 'token_limit'), ('mystery', 'error'), (None, 'error')],
)
def test_anthropic_reply_with_nothing_to_continue_from_ends_the_run(sdk, stop, termination):
    """Without an action, a full context window is a bound the run hit and a stop nobody
    knows, or none at all, is an error; none is asked to continue."""
    client = sdk('anthropic', [anthropic_response([], stop_reason=stop)])
    session = FakeSession()

    result = AnthropicComputerAgent('test').run(
        session, session.observation, task='Task', budget=Budget(max_turns=5)
    )

    assert result.termination_reason == termination
    assert result.error == f'Response did not complete: {stop or "no stop reason"}'
    # A bound the run hit is graded as cut short, never left without a verdict.
    assert session.abandoned == [] and session.truncated is (termination == 'token_limit')
    assert len(client.requests) == 1


LEFT_CLICK = {
    'type': 'tool_use',
    'id': 'call-1',
    'name': 'left_click',
    'input': {'coordinate': [10, 20]},
}


def test_anthropic_actions_cut_at_the_context_window_never_run(sdk):
    """A full context window cuts a reply as the output maximum does: a bound the run hit."""
    cut = anthropic_response([LEFT_CLICK], stop_reason='model_context_window_exceeded')
    sdk('anthropic', [cut])
    session = FakeSession()

    result = AnthropicComputerAgent('test').run(
        session, session.observation, task='Task', budget=Budget()
    )

    assert result.termination_reason == 'token_limit'
    assert session.abandoned == [] and session.truncated
    assert not result.trajectory.steps


@pytest.mark.parametrize('provider', ['anthropic', 'openai'])
def test_a_budget_that_stops_at_any_cut_reply_ends_as_output_limit(sdk, provider):
    """``stop_on_output_limit`` is the caller's own rule for a cut reply: the run ends as
    ``output_limit``, which a screen report scores 0, never as ``token_limit``."""
    if provider == 'anthropic':
        sdk('anthropic', [anthropic_response([LEFT_CLICK], stop_reason='max_tokens')])
        agent = AnthropicComputerAgent('test')
    else:
        cut = {'reason': 'max_output_tokens'}
        sdk('openai', [openai_response([CLICK], status='incomplete', incomplete_details=cut)])
        agent = OpenAIComputerAgent('test')
    session = FakeSession()

    result = agent.run(
        session, session.observation, task='Task', budget=Budget(stop_on_output_limit=True)
    )

    assert result.termination_reason == 'output_limit'
    assert session.abandoned == [] and session.truncated
    assert not result.trajectory.steps


@pytest.mark.parametrize('output', [[], [CLICK]], ids=['no_call', 'call'])
@pytest.mark.parametrize(
    ('details', 'termination'),
    [({'reason': 'max_output_tokens'}, 'token_limit'),
     ({'reason': 'content_filter'}, 'error'), (None, 'error')],
    ids=['max_output_tokens', 'content_filter', 'no_details'],
)  # fmt: skip
def test_openai_incomplete_response_stops_without_acting(sdk, output, details, termination):
    response = openai_response(output, status='incomplete')
    if details:
        response['incomplete_details'] = details
    client = sdk('openai', [response])
    session = FakeSession()
    result = OpenAIComputerAgent('test').run(
        session, session.observation, task='Task', budget=Budget(max_turns=5)
    )
    assert result.termination_reason == termination
    reason = (details or {}).get('reason', 'incomplete')
    assert result.error == f'Response did not complete: {reason}'
    # Ended at the model's output maximum: a bound the run hit, so graded as cut short.
    assert session.abandoned == [] and session.truncated is (termination == 'token_limit')
    assert len(client.requests) == 1
    assert 'max_output_tokens' not in client.requests[0] and client.requests[0]['reasoning'] == {
        'effort': 'max'
    }
    assert not result.trajectory.steps
    assert result.usage.output_tokens == 10


@pytest.mark.parametrize('agent', [AnthropicComputerAgent, OpenAIComputerAgent])
def test_unknown_prices_reject_usd_budget_before_sdk_import(agent):
    session = FakeSession()
    with pytest.raises(ValueError, match='TokenPrices'):
        agent('unknown').run(
            session, session.observation, task='Task', budget=Budget(max_cost_usd=1)
        )


def test_cost_cap_stops_before_applying_returned_actions(sdk):
    prices = TokenPrices(
        input_per_million=100,
        output_per_million=100,
        cache_read_per_million=100,
        cache_write_per_million=100,
        source='test rates',
    )
    sdk(
        'openai',
        [
            openai_response(
                [
                    {
                        'type': 'computer_call',
                        'call_id': 'call',
                        'action': {'type': 'click', 'x': 1, 'y': 2},
                    }
                ]
            )
        ],
    )
    session = FakeSession()
    result = OpenAIComputerAgent('test', prices).run(
        session, session.observation, task='Task', budget=Budget(max_cost_usd=0.001)
    )
    assert result.termination_reason == 'cost_budget'
    assert result.cost.usd == pytest.approx(0.011)
    assert not result.trajectory.steps


def test_api_failure_cost_unknown_and_no_retry(sdk):
    client = sdk('anthropic', [RuntimeError('secret must not appear in result')])
    session = FakeSession()
    result = AnthropicComputerAgent('test').run(
        session, session.observation, task='Task', budget=Budget()
    )
    assert result.termination_reason == 'setup_error'
    assert result.cost.usd is None
    assert 'secret' not in result.error
    assert len(client.requests) == 1


@pytest.mark.parametrize(
    'agent,provider,response,reason',
    [
        (AnthropicComputerAgent, 'anthropic', anthropic_response([], usage=None), 'error'),
        (
            OpenAIComputerAgent,
            'openai',
            openai_response([], usage={'output_tokens': 1}),
            'provider_error',
        ),
    ],
)
def test_missing_provider_usage_never_reports_zero_cost(sdk, agent, provider, response, reason):
    sdk(provider, [response])
    session = FakeSession()
    result = agent('test').run(session, session.observation, task='Task', budget=Budget())
    assert result.termination_reason == reason
    assert result.cost.usd is None
    assert 'billing unknown' in result.cost.provenance


@pytest.mark.parametrize(
    ('error', 'named'),
    [
        (None, ''),
        (
            {'code': 'server_error', 'message': 'The server had an error'},
            ' (server_error: The server had an error)',
        ),
        ({'code': 'server_error', 'message': ''}, ' (server_error)'),
        ({'code': 'invalid_prompt', 'message': 'No.'}, ' (invalid_prompt: No.)'),  # no safety block
        # Shapes another endpoint behind the same API may send.
        ({'code': 500, 'message': 'boom'}, ' (500: boom)'),
        ({'code': ['bad'], 'message': 'boom'}, " (['bad']: boom)"),
        ('boom', ' (boom)'),
    ],
    ids=['no_error', 'code_and_message', 'code_only', 'other', 'numeric_code', 'list', 'text_only'],
)
def test_failed_openai_response_cannot_execute_actions(sdk, error, named):
    """The provider's own error is kept: an outage is worth a retry, a content block is not."""
    sdk(
        'openai',
        [
            openai_response(
                [
                    {
                        'type': 'computer_call',
                        'call_id': 'call',
                        'action': {'type': 'click', 'x': 1, 'y': 2},
                    }
                ],
                status='failed',
                error=error,
            )
        ],
    )
    session = FakeSession()
    result = OpenAIComputerAgent('test').run(
        session, session.observation, task='Task', budget=Budget()
    )
    failed = f'Response did not complete: failed{named}'
    assert (result.termination_reason, result.error) == ('provider_error', failed)
    assert session.abandoned == [('provider_error', failed)]
    assert not result.trajectory.steps


@pytest.mark.parametrize(
    ('earlier', 'output', 'answered'),
    [
        (True, [], True),  # an earlier reply of the run
        (False, [CLICK], True),  # the blocked reply's own output
        (False, [], False),  # only the task came before the block
    ],
)
@pytest.mark.parametrize('code', BLOCK_CODES)
def test_openai_safety_block_is_the_policys_only_after_the_first_model_output(
    sdk, code, earlier, output, answered
):
    error = {'code': code, 'message': 'This content was flagged.'}
    blocked = openai_response(output, status='failed', error=error)
    sdk('openai', [openai_response([CLICK]), blocked] if earlier else [blocked])
    session = FakeSession()
    result = OpenAIComputerAgent('test').run(
        session, session.observation, task='Task', budget=Budget()
    )
    failed = f'Response did not complete: failed ({code}: This content was flagged.)'
    ran = [action.action_type for _, action in result.trajectory.steps]
    assert ran == (['click'] if earlier else [])  # a call in the blocked reply never ran
    if answered:  # the conversation set it off: scored on the state reached, like a refusal
        assert (result.termination_reason, result.error) == ('safety_check', failed)
        assert session.abandoned == []
    else:  # the task itself did: no verdict, and the error says so to the gym's owner
        failed = f'Task triggers provider safety: {failed}'
        assert (result.termination_reason, result.error) == ('provider_error', failed)
        assert session.abandoned == [('provider_error', failed)]


def test_failed_openai_response_without_usage_is_still_no_verdict(sdk):
    sdk('openai', [openai_response([], status='failed', usage=None)])
    session = FakeSession()
    result = OpenAIComputerAgent('test').run(
        session, session.observation, task='Task', budget=Budget()
    )
    assert result.termination_reason == 'provider_error'
    assert [kind for kind, _ in session.abandoned] == ['provider_error']


def test_deadline_after_response_prevents_tool_execution(sdk, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr('deepgym.agents.base.time.monotonic', lambda: clock[0])
    client = sdk(
        'openai',
        [
            openai_response(
                [
                    {
                        'type': 'computer_call',
                        'call_id': 'call',
                        'action': {'type': 'click', 'x': 1, 'y': 2},
                    }
                ]
            )
        ],
    )
    create = client.create

    def delayed(**kwargs):
        clock[0] = 10
        return create(**kwargs)

    client.create = delayed
    session = FakeSession()
    result = OpenAIComputerAgent('test').run(
        session, session.observation, task='Task', budget=Budget(max_seconds=5)
    )
    assert result.termination_reason == 'time_budget'
    assert not result.trajectory.steps
    assert result.usage.input_tokens == 80


@pytest.mark.parametrize(
    'agent,provider,response',
    [
        (
            AnthropicComputerAgent,
            'anthropic',
            anthropic_response(
                [
                    {
                        'type': 'tool_use',
                        'id': 'call',
                        'name': 'left_click',
                        'input': {'coordinate': [1, 2]},
                    }
                ]
            ),
        ),
        (
            OpenAIComputerAgent,
            'openai',
            openai_response(
                [
                    {
                        'type': 'computer_call',
                        'call_id': 'call',
                        'action': {'type': 'click', 'x': 1, 'y': 2},
                    }
                ]
            ),
        ),
    ],
)
@pytest.mark.parametrize('expired', [False, True])
def test_session_failure_preserves_accounting(sdk, monkeypatch, agent, provider, response, expired):
    from deepgym.exceptions import SandboxError, TimeoutError

    clock = [0.0]
    monkeypatch.setattr('deepgym.agents.base.time.monotonic', lambda: clock[0])
    client = sdk(provider, [response])
    session = FakeSession()

    def failed_step(action, *, timeout):
        session.trajectory.steps.append((session.observation, action))
        session.done = True
        if expired:
            clock[0] = 10
            raise TimeoutError('sensitive backend context')
        raise SandboxError('sensitive backend context')

    session.step = failed_step
    prices = TokenPrices(
        input_per_million=100,
        output_per_million=100,
        cache_read_per_million=100,
        cache_write_per_million=100,
        source='test rates',
    )
    result = agent('test', prices).run(
        session, session.observation, task='Task', budget=Budget(max_seconds=5)
    )
    assert result.termination_reason == ('time_budget' if expired else 'error')
    assert result.turns == 1
    assert result.cost.usd == pytest.approx(0.011)
    assert result.usage.output_tokens == 10
    assert len(result.trajectory.steps) == 1
    assert result.error == f'Session step failed: {"TimeoutError" if expired else "SandboxError"}'
    assert client.closed


@pytest.mark.parametrize(
    'agent,provider,response',
    [
        (
            AnthropicComputerAgent,
            'anthropic',
            anthropic_response(
                [
                    {
                        'type': 'tool_use',
                        'id': 'call',
                        'name': 'left_click',
                        'input': {'coordinate': [1, 2]},
                    }
                ]
            ),
        ),
        (
            OpenAIComputerAgent,
            'openai',
            openai_response(
                [
                    {
                        'type': 'computer_call',
                        'call_id': 'call',
                        'action': {'type': 'click', 'x': 1, 'y': 2},
                    }
                ]
            ),
        ),
    ],
)
def test_two_step_session_allows_two_click_turns(sdk, agent, provider, response):
    client = sdk(provider, [response, response])
    session = FakeSession(max_steps=2)
    result = agent('test').run(session, session.observation, task='Task', budget=Budget())
    assert result.termination_reason == 'session_done'
    assert len(client.requests) == 2
    assert result.turns == 2
    assert [action.action_type for _, action in result.trajectory.steps] == ['click', 'click']
    assert len(result.trajectory.step_rewards) == 2
    assert result.trajectory.final_observation.step == 2
    if provider == 'anthropic':
        results = client.requests[1]['messages'][2]['content']
        assert results[-1]['content'][-1]['source']['data'] == 'image-1'
    else:
        assert client.requests[1]['input'][0]['output']['image_url'].endswith('image-1')


@pytest.mark.parametrize(
    'agent,provider,response,completed',
    [
        (
            AnthropicComputerAgent,
            'anthropic',
            anthropic_response(
                [
                    {
                        'type': 'tool_use',
                        'id': 'first',
                        'name': 'left_click',
                        'input': {'coordinate': [1, 2]},
                    },
                    {'type': 'tool_use', 'id': 'bad', 'name': 'hold_key', 'input': {'text': 'a'}},
                    {
                        'type': 'tool_use',
                        'id': 'skip',
                        'name': 'type',
                        'input': {'text': 'must not type'},
                    },
                ]
            ),
            anthropic_response([]),
        ),
        (
            OpenAIComputerAgent,
            'openai',
            openai_response(
                [
                    {
                        'type': 'computer_call',
                        'call_id': 'call',
                        'actions': [
                            {'type': 'click', 'x': 1, 'y': 2},
                            {'type': 'unsupported'},
                            {'type': 'type', 'text': 'must not type'},
                        ],
                    }
                ]
            ),
            openai_response([]),
        ),
    ],
)
def test_rejected_later_action_reuses_last_successful_observation(
    sdk,
    agent,
    provider,
    response,
    completed,
):
    client = sdk(provider, [response, completed])
    session = FakeSession()
    result = agent('test').run(session, session.observation, task='Task', budget=Budget())
    assert result.termination_reason == 'completed'
    assert [action.action_type for _, action in result.trajectory.steps] == ['click']
    if provider == 'anthropic':
        results = client.requests[1]['messages'][2]['content']
        assert results[0]['content'][-1]['source']['data'] == 'image-1'
        assert results[1]['is_error'] and results[2]['is_error']
        assert isinstance(results[1]['content'], str) and isinstance(results[2]['content'], str)
    else:
        assert client.requests[1]['input'][0]['output']['image_url'].endswith('image-1')
        assert 'Action rejected' in client.requests[1]['input'][1]['content']


@pytest.mark.parametrize(
    'agent,provider,response,completed',
    [
        (
            AnthropicComputerAgent,
            'anthropic',
            anthropic_response(
                [
                    {
                        'type': 'tool_use',
                        'id': 'call',
                        'name': 'left_click',
                        'input': {'coordinate': [1, 2]},
                    }
                ]
            ),
            anthropic_response([]),
        ),
        (
            OpenAIComputerAgent,
            'openai',
            openai_response(
                [
                    {
                        'type': 'computer_call',
                        'call_id': 'call',
                        'action': {'type': 'click', 'x': 1, 'y': 2},
                    }
                ]
            ),
            openai_response([]),
        ),
    ],
)
def test_missing_action_screenshot_gets_one_fresh_observation(
    sdk,
    agent,
    provider,
    response,
    completed,
):
    client = sdk(provider, [response, completed])
    session = FakeSession()
    original_step = session.step

    def missing_first_screenshot(action, *, timeout):
        result = original_step(action, timeout=timeout)
        if result.observation.step == 1:
            return StepResult(result.observation.model_copy(update={'screenshot': None}), 0, False)
        return result

    session.step = missing_first_screenshot
    result = agent('test').run(session, session.observation, task='Task', budget=Budget())
    assert result.termination_reason == 'completed'
    assert [action.action_type for _, action in result.trajectory.steps] == ['click', 'screenshot']
    if provider == 'anthropic':
        results = client.requests[1]['messages'][2]['content']
        assert results[-1]['content'][-1]['source']['data'] == 'image-2'
    else:
        assert client.requests[1]['input'][0]['output']['image_url'].endswith('image-2')


def test_openai_rejected_batch_gets_one_fresh_observation(sdk):
    client = sdk(
        'openai',
        [
            openai_response(
                [
                    {
                        'type': 'computer_call',
                        'call_id': 'call',
                        'actions': [
                            {'type': 'unsupported'},
                            {'type': 'type', 'text': 'must not type'},
                        ],
                    }
                ]
            ),
            openai_response([]),
        ],
    )
    session = FakeSession()
    result = OpenAIComputerAgent('test').run(
        session, session.observation, task='Task', budget=Budget()
    )
    assert result.termination_reason == 'completed'
    assert [action.action_type for _, action in result.trajectory.steps] == ['screenshot']
    assert client.requests[1]['input'][0]['output']['image_url'].endswith('image-1')


def test_screenshot_never_attached_to_an_error_result(sdk):
    failing = {
        'type': 'tool_use',
        'id': 'bad',
        'name': 'middle_click',
        'input': {'coordinate': [1, 1]},
    }
    client = sdk(
        'anthropic',
        [anthropic_response([failing], stop_reason='tool_use'), anthropic_response([])],
    )
    session = FakeSession()
    AnthropicComputerAgent('test').run(session, session.observation, task='Task', budget=Budget())
    follow_up = client.requests[1]['messages'][2]['content']
    result = follow_up[0]
    assert result['type'] == 'tool_result' and result['is_error'] is True
    assert isinstance(result['content'], str)
    assert follow_up[-1]['type'] == 'image'


@pytest.mark.parametrize('effort', ['high', None])
def test_anthropic_requests_cache_the_prefix_and_set_thinking(sdk, effort):
    client = sdk('anthropic', [anthropic_response([])])
    session = FakeSession()
    AnthropicComputerAgent('test', effort=effort).run(
        session, session.observation, task='Task', budget=Budget()
    )
    request = client.requests[0]
    assert request['cache_control'] == {'type': 'ephemeral'}
    if effort:
        assert request['thinking']['type'] == 'adaptive'
        assert request['output_config'] == {'effort': 'high'}
    else:
        assert 'thinking' not in request and 'output_config' not in request


def test_anthropic_requests_default_to_maximum_effort_and_output(sdk):
    client = sdk('anthropic', [anthropic_response([])])
    session = FakeSession()

    AnthropicComputerAgent('test').run(session, session.observation, task='Task', budget=Budget())

    request = client.requests[0]
    assert request['max_tokens'] == ANTHROPIC_MAX_TOKENS
    assert request['output_config'] == {'effort': 'max'}


def _sse(*events: dict) -> bytes:
    return b''.join(f'event: {e["type"]}\ndata: {json.dumps(e)}\n\n'.encode() for e in events)


START = {
    'type': 'message_start',
    'message': {
        'id': 'msg',
        'type': 'message',
        'role': 'assistant',
        'model': 'test',
        'content': [],
        'stop_reason': None,
        'stop_sequence': None,
        'usage': {'input_tokens': 100, 'output_tokens': 1},
    },
}
OUT = {'output_tokens': 5}
CLICK_EVENTS = (
    {
        'type': 'content_block_start',
        'index': 0,
        'content_block': {'type': 'tool_use', 'id': 'c1', 'name': 'left_click', 'input': {}},
    },
    {
        'type': 'content_block_delta',
        'index': 0,
        'delta': {'type': 'input_json_delta', 'partial_json': '{"coordinate": [10, 20]}'},
    },
    {'type': 'content_block_stop', 'index': 0},
)


DELTA = {
    'type': 'message_delta',
    'delta': {'stop_reason': 'tool_use'},
    'usage': {'output_tokens': 5},
}


@pytest.mark.parametrize('written', [5, 'abc', [1, 2], True])
def test_anthropic_input_that_is_no_object_is_rejected_and_the_run_goes_on(sdk, written):
    """The model writes the JSON of its input: a crash would have spared the run its grade."""
    call = {'type': 'tool_use', 'id': 'call-1', 'name': 'left_click', 'input': written}
    done = {'type': 'text', 'text': 'Done.'}
    client = sdk('anthropic', [anthropic_response([call]), anthropic_response([done])])
    session = FakeSession()

    result = AnthropicComputerAgent('test').run(
        session, session.observation, task='Task', budget=Budget()
    )

    assert (result.termination_reason, session.abandoned) == ('completed', [])
    said = client.requests[1]['messages'][2]['content'][0]
    assert said['is_error'] and 'must be a JSON object' in said['content']


@pytest.mark.parametrize('failure', ['eof', 'disconnect', 'eof_after_delta', 'empty'])
def test_anthropic_unfinished_stream_never_acts(monkeypatch, failure):
    anthropic = pytest.importorskip('anthropic')
    httpx = transport('anthropic')
    body = {  # none of these streams reaches message_stop
        'eof': _sse(START, *CLICK_EVENTS),
        'disconnect': _sse(START, *CLICK_EVENTS),
        'eof_after_delta': _sse(START, *CLICK_EVENTS, DELTA),
        'empty': b'',
    }[failure]

    class Cut(httpx.SyncByteStream):
        def __iter__(self):
            yield body
            if failure == 'disconnect':
                raise httpx.RemoteProtocolError('peer closed connection')

    def handler(request):
        return httpx.Response(200, headers={'content-type': 'text/event-stream'}, stream=Cut())

    real = anthropic.Anthropic

    def client(**kwargs):
        transport = httpx.MockTransport(handler)
        return real(api_key='test', http_client=httpx.Client(transport=transport), max_retries=0)

    monkeypatch.setattr(anthropic, 'Anthropic', client)
    session = FakeSession()
    result = AnthropicComputerAgent('test').run(
        session, session.observation, task='Task', budget=Budget()
    )
    assert result.termination_reason == 'provider_error'  # the provider cut it: no verdict
    assert [kind for kind, _ in session.abandoned] == ['provider_error']
    assert not result.trajectory.steps  # the half-received click was not executed
    assert result.usage.input_tokens == (
        0 if failure == 'empty' else 100
    )  # observed usage kept once
    assert result.cost.usd is None and 'billing unresolved' in result.cost.provenance


def test_anthropic_actions_cut_at_max_tokens_never_run(monkeypatch):
    anthropic = pytest.importorskip('anthropic')
    httpx = transport('anthropic')
    limit = {'type': 'message_delta', 'delta': {'stop_reason': 'max_tokens'}, 'usage': OUT}
    text = (
        {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}},
        {'type': 'content_block_stop', 'index': 0},
        {'type': 'message_delta', 'delta': {'stop_reason': 'end_turn'}, 'usage': OUT},
        {'type': 'message_stop'},
    )
    bodies = iter([_sse(START, *CLICK_EVENTS, limit, {'type': 'message_stop'}), _sse(START, *text)])

    def handler(request):
        return httpx.Response(
            200, headers={'content-type': 'text/event-stream'}, content=next(bodies)
        )

    real = anthropic.Anthropic

    def client(**kwargs):
        transport = httpx.MockTransport(handler)
        return real(api_key='test', http_client=httpx.Client(transport=transport), max_retries=0)

    monkeypatch.setattr(anthropic, 'Anthropic', client)
    session = FakeSession()
    result = AnthropicComputerAgent('test').run(
        session, session.observation, task='Task', budget=Budget()
    )
    assert result.termination_reason == 'token_limit' and 'max_tokens' in result.error
    # A bound the run hit: graded as cut short.
    assert session.abandoned == [] and session.truncated
    assert not result.trajectory.steps  # the click it was cut in never ran
    assert result.usage.output_tokens == 5  # the response is still accounted


def test_anthropic_completed_stream_acts(monkeypatch):
    anthropic = pytest.importorskip('anthropic')
    httpx = transport('anthropic')
    done = (
        {'type': 'message_delta', 'delta': {'stop_reason': 'tool_use'}, 'usage': OUT},
        {'type': 'message_stop'},
    )
    text = (
        {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}},
        {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'Ok'}},
        {'type': 'content_block_stop', 'index': 0},
        {'type': 'message_delta', 'delta': {'stop_reason': 'end_turn'}, 'usage': OUT},
        {'type': 'message_stop'},
    )
    bodies = iter([_sse(START, *CLICK_EVENTS, *done), _sse(START, *text)])

    def handler(request):
        return httpx.Response(
            200, headers={'content-type': 'text/event-stream'}, content=next(bodies)
        )

    real = anthropic.Anthropic

    def client(**kwargs):
        transport = httpx.MockTransport(handler)
        return real(api_key='test', http_client=httpx.Client(transport=transport), max_retries=0)

    monkeypatch.setattr(anthropic, 'Anthropic', client)
    session = FakeSession()
    result = AnthropicComputerAgent('test').run(
        session, session.observation, task='Task', budget=Budget()
    )
    assert result.termination_reason == 'completed'
    assert [action.action_type for _, action in result.trajectory.steps] == ['click']


def test_unlimited_budget_sends_no_deadline(sdk):
    client = sdk('anthropic', [anthropic_response([{'type': 'text', 'text': 'Done'}])])
    session = FakeSession()
    result = AnthropicComputerAgent('test').run(
        session, session.observation, task='Task', budget=Budget(max_turns=None, max_seconds=None)
    )
    assert result.termination_reason == 'completed'
    assert client.requests[0]['timeout'] is None
