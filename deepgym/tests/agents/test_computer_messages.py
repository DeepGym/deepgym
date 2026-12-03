"""The computer agents' model messages: on the result, on traced steps and on the trace."""

import json

import pytest

from deepgym.agents.base import Budget
from deepgym.agents.computer import _SYSTEM, AnthropicComputerAgent, OpenAIComputerAgent
from deepgym.traces import load_trace
from tests.agents.test_computer import (
    CLOSING,
    PRICES,
    FakeSession,
    _traced,
    anthropic_response,
    openai_response,
)

CLICK = {'type': 'tool_use', 'id': 'c1', 'name': 'left_click', 'input': {'coordinate': [1, 2]}}
OPENAI_CLICK = {
    'type': 'computer_call',
    'call_id': 'c1',
    'action': {'type': 'click', 'x': 1, 'y': 2, 'button': 'left'},
}
SCREENSHOTS = ('aW1hZ2U=', 'image-')  # the fake desktop's first screenshot, then image-<step>


def _payloads(messages):
    return [json.loads(message.content) for message in messages]


def _no_screenshot(messages):
    return not any(shot in message.content for message in messages for shot in SCREENSHOTS)


def _first_action_shows_nothing(traced):
    """Make the desktop under *traced* return no screenshot after its first action."""
    desktop = traced._session
    step = desktop.step

    def stepped(action, *, timeout=None):
        result = step(action, timeout=timeout)
        if result.observation.step > 1:
            return result
        blank = result.observation.model_copy(update={'screenshot': None})
        return result._replace(observation=blank)

    desktop.step = stepped


@pytest.mark.parametrize('provider', sorted(CLOSING))
def test_traced_steps_carry_the_messages_behind_them(sdk, tmp_path, provider):
    responses, agent, _ = CLOSING[provider]
    sdk(provider, responses)
    with _traced(tmp_path / 't.jsonl') as tr:
        result = agent('test-model', PRICES).run(tr, tr.start(), task='Do it', budget=Budget())

    trace = load_trace(tmp_path / 't.jsonl')
    first, second = trace.steps
    assert [(m.role, m.content) for m in first.messages[:2]] == [
        ('system', _SYSTEM),
        ('user', 'Do it'),
    ]
    assert [m.role for m in first.messages] == ['system', 'user', 'assistant']
    assert json.loads(first.messages[-1].content) == responses[0]
    assert second.messages == ()  # the same reply's second action
    # What was sent back, then the closing answer, which no action followed.
    sent_back = ['tool'] * (2 if provider == 'anthropic' else 1)
    assert [m.role for m in trace.unattached_messages] == [*sent_back, 'assistant']
    assert json.loads(trace.unattached_messages[-1].content) == responses[1]
    assert result.messages == (*first.messages, *trace.unattached_messages)
    assert _no_screenshot(result.messages)


def test_anthropic_thinking_and_results_are_kept_without_the_screenshot(sdk, tmp_path):
    thinking = {'type': 'thinking', 'thinking': 'The Save button is at 1, 2', 'signature': 's'}
    click = anthropic_response([thinking, CLICK])
    bad = {**CLICK, 'id': 'c2', 'input': {}}  # no coordinate: rejected
    sdk('anthropic', [click, anthropic_response([bad]), anthropic_response([])])
    with _traced(tmp_path / 't.jsonl') as tr:
        result = AnthropicComputerAgent('m').run(tr, tr.start(), task='Do it', budget=Budget())

    trace = load_trace(tmp_path / 't.jsonl')
    assert result.termination_reason == 'completed'
    click_step, screenshot_step = trace.steps
    assert json.loads(click_step.messages[-1].content)['content'][0] == thinking
    # The second reply's only action was rejected: the fresh screenshot is its step.
    tool, reply = _payloads(screenshot_step.messages)
    assert tool == {
        'type': 'tool_result',
        'tool_use_id': 'c1',
        'toolset_name': 'computer',
        'content': 'OK',
    }
    assert reply['content'] == [bad]
    rejected, closing = _payloads(trace.unattached_messages)
    assert rejected['is_error'] and rejected['content'].startswith('Action rejected')
    assert closing['content'] == []
    assert _no_screenshot(result.messages)


def test_openai_outputs_and_notes_are_kept_without_the_screenshot(sdk, tmp_path):
    bad = {**OPENAI_CLICK, 'call_id': 'c2', 'action': {'type': 'unknown'}}
    responses = [openai_response([OPENAI_CLICK, bad]), openai_response([])]
    sdk('openai', responses)
    with _traced(tmp_path / 't.jsonl') as tr:
        result = OpenAIComputerAgent('m').run(tr, tr.start(), task='Do it', budget=Budget())

    trace = load_trace(tmp_path / 't.jsonl')
    assert [step.action.action_type for step in trace.steps] == ['click', 'screenshot']
    assert [m.role for m in trace.steps[0].messages] == ['system', 'user', 'assistant']
    assert trace.steps[1].messages == ()  # the fresh screenshot after the rejected call
    roles = [m.role for m in trace.unattached_messages]
    assert roles == ['tool', 'tool', 'user', 'assistant']
    first, second = _payloads(trace.unattached_messages[:2])
    assert first == {
        'type': 'computer_call_output',
        'call_id': 'c1',
        'output': {'type': 'computer_screenshot'},
    }
    assert second['call_id'] == 'c2'
    assert trace.unattached_messages[2].content.startswith('Action rejected')
    assert _no_screenshot(result.messages)


@pytest.mark.parametrize(
    'agent,provider,click',
    [
        (AnthropicComputerAgent, 'anthropic', anthropic_response([CLICK])),
        (OpenAIComputerAgent, 'openai', openai_response([OPENAI_CLICK])),
    ],
)
def test_a_fresh_screenshot_takes_no_messages(sdk, tmp_path, agent, provider, click):
    done = anthropic_response([]) if provider == 'anthropic' else openai_response([])
    sdk(provider, [click, done])
    with _traced(tmp_path / 't.jsonl') as tr:
        _first_action_shows_nothing(tr)
        agent('m').run(tr, tr.start(), task='Do it', budget=Budget())

    click_step, screenshot_step = load_trace(tmp_path / 't.jsonl').steps
    assert [m.role for m in click_step.messages] == ['system', 'user', 'assistant']
    assert screenshot_step.action.action_type == 'screenshot'
    assert screenshot_step.messages == ()


@pytest.mark.parametrize(
    'agent,provider,click,sent_back',
    [
        (AnthropicComputerAgent, 'anthropic', anthropic_response([CLICK]), ['tool']),
        # An OpenAI call's output is the screenshot after it, and an ended episode has none.
        (OpenAIComputerAgent, 'openai', openai_response([OPENAI_CLICK]), []),
    ],
)
def test_what_was_sent_back_is_kept_when_the_episode_ends(
    sdk, tmp_path, agent, provider, click, sent_back
):
    sdk(provider, [click])
    with _traced(tmp_path / 't.jsonl', max_steps=1) as tr:
        _first_action_shows_nothing(tr)  # an ended desktop takes no fresh screenshot either
        result = agent('m').run(tr, tr.start(), task='Do it', budget=Budget())

    trace = load_trace(tmp_path / 't.jsonl')
    assert result.termination_reason == 'session_done'
    assert [m.role for m in trace.unattached_messages] == sent_back
    assert result.messages == (*trace.steps[0].messages, *trace.unattached_messages)


@pytest.mark.parametrize('provider', sorted(CLOSING))
def test_an_untraced_run_returns_every_message(sdk, provider):
    responses, agent, _ = CLOSING[provider]
    sdk(provider, responses)
    session = FakeSession()
    result = agent('m').run(session, session.observation, task='Do it', budget=Budget())

    assert result.messages[0].content == _SYSTEM
    assert _payloads(m for m in result.messages if m.role == 'assistant') == responses
    assert _no_screenshot(result.messages)


def test_the_note_to_go_on_after_a_cut_reply_is_kept(sdk):
    cut = anthropic_response([{'type': 'text', 'text': 'Looking'}], stop_reason='max_tokens')
    sdk('anthropic', [cut, anthropic_response([{'type': 'text', 'text': 'Finished'}])])
    session = FakeSession()
    result = AnthropicComputerAgent('m').run(
        session, session.observation, task='Do it', budget=Budget()
    )

    roles = [message.role for message in result.messages]
    assert roles == ['system', 'user', 'assistant', 'user', 'assistant']
    assert result.messages[3].content == 'Continue from the output limit.'


def test_a_wait_longer_than_the_time_left_never_runs(sdk):
    wait = {'type': 'tool_use', 'id': 'c1', 'name': 'wait', 'input': {'duration': 30}}
    sdk('anthropic', [anthropic_response([wait])])
    session = FakeSession()
    result = AnthropicComputerAgent('m').run(
        session, session.observation, task='Do it', budget=Budget(max_seconds=20)
    )

    assert result.termination_reason == 'time_budget'
    assert result.trajectory.steps == []
