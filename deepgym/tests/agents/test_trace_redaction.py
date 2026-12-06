"""A credential an agent's model writes is redacted in what leaves the run (the trace, the
agent's result) and nowhere else: the provider, the session and the verifier get it whole.
The trace schema's own is never redacted, so a found value never changes a field or a
verdict."""

import json

import pytest

from deepgym.agents import AnthropicToolAgent, Budget, OpenAIToolAgent
from deepgym.agents.base import play_episode
from deepgym.agents.cli import ClaudeCodeAgent
from deepgym.agents.computer import AnthropicComputerAgent, OpenAIComputerAgent
from deepgym.cli_runtime import CliExecution, CliRequest, EventObserver
from deepgym.models import MultiTurnEnvironment
from deepgym.redaction import MARK
from deepgym.sandboxes import ExecResult
from deepgym.session import Session
from deepgym.traces import load_trace
from tests import http_app
from tests.agents import test_api as tool
from tests.agents.test_cli import SetupWriterBackend
from tests.agents.test_computer import _Startable, _traced, anthropic_response, openai_response
from tests.agents.test_computer_messages import CLICK, OPENAI_CLICK

KEY = 'sk-ant-api03-' + 'FAKE0fake1' * 3  # found by its token prefix alone
SAID = f'I will use {KEY} here.'
REDACTED = f'I will use {MARK} here.'
# A final verifier that passes only when the reply it reads holds the key, and quotes the
# reply in each of its texts: its details, a case and its stderr.
SEES_KEY = (
    'import json, os, pathlib, sys\n'
    'reply = pathlib.Path(os.environ["DEEPGYM_FINAL_REPLY"]).read_text(encoding="utf-8")\n'
    f'ok = {KEY!r} in reply\n'
    'print(reply, file=sys.stderr)\n'
    'case = {"id": "reply", "passed": ok, "actual_summary": reply}\n'
    'print(json.dumps({"score": float(ok), "passed": ok, "details": reply, "cases": [case]}))\n'
)
FAILS = 'import json\nprint(json.dumps({"score": 0.0, "passed": False}))\n'


def computer(said: str) -> dict[str, tuple[type, list[dict]]]:
    """Each computer agent by provider, and its model's responses: *said* and a click, then
    *said* alone."""
    return {
        'anthropic': (
            AnthropicComputerAgent,
            [
                anthropic_response([{'type': 'text', 'text': said}, CLICK]),
                anthropic_response([{'type': 'text', 'text': said}]),
            ],
        ),
        'openai': (
            OpenAIComputerAgent,
            [
                openai_response(
                    [
                        {'type': 'message', 'content': [{'type': 'output_text', 'text': said}]},
                        OPENAI_CLICK,
                    ]
                ),
                openai_response(
                    [{'type': 'message', 'content': [{'type': 'output_text', 'text': said}]}]
                ),
            ],
        ),
    }


COMPUTER = computer(SAID)
# An action the model names by the key: the agent rejects it, quoting the name in what it
# sends back, a tool result for Anthropic and a text note for OpenAI.
REJECTED = {
    'anthropic': (
        AnthropicComputerAgent,
        [
            anthropic_response([{'type': 'tool_use', 'id': 'c1', 'name': KEY, 'input': {}}]),
            anthropic_response([]),
        ],
        'tool',
    ),
    'openai': (
        OpenAIComputerAgent,
        [
            openai_response([{'type': 'computer_call', 'call_id': 'c1', 'action': {'type': KEY}}]),
            openai_response([]),
        ],
        'user',
    ),
}


def _replying(monkeypatch, provider, *replies):
    """The agent of *provider*, whose model says each of *replies* in turn, calling the
    tracker after each but the last, which calls done."""
    calls = [('tracker', tool.GET_BUG, f'call-{number}') for number in range(1, len(replies))]
    calls.append(('done', {}, f'call-{len(replies)}'))
    if provider == 'anthropic':
        bodies = [
            tool.stream(tool.text(said), tool.use(*call)) for said, call in zip(replies, calls)
        ]
        return AnthropicToolAgent('test'), tool.anthropic(monkeypatch, *bodies)
    bodies = [
        tool.response(tool.message(said), tool.function_call(*call))
        for said, call in zip(replies, calls)
    ]
    return OpenAIToolAgent('test'), tool.openai(monkeypatch, *bodies)


def _recorded_messages(path):
    trace = load_trace(path)
    return [*(m for step in trace.steps for m in step.messages), *trace.unattached_messages]


def _assert_redacted(path, result):
    """No copy of KEY in the trace file or what the agent returned, and the reply kept in
    both with it replaced, still JSON."""
    assert KEY not in path.read_text() and KEY not in result.model_dump_json()
    assert result.final_text == REDACTED
    first = load_trace(path).steps[0].messages[-1]
    assert first.role == 'assistant' and REDACTED in first.content
    assert first == result.messages[2]
    json.loads(first.content)


@pytest.mark.parametrize('provider', ['anthropic', 'openai'])
def test_a_key_the_reply_holds_is_redacted_in_every_event_and_graded_whole(
    app, monkeypatch, tmp_path, provider
):
    agent, sent = _replying(monkeypatch, provider, SAID, SAID)
    # The reply reaches the final reply, the verifier's texts and an error that quotes it.
    with pytest.raises(RuntimeError, match='Stopped after'):
        with tool._traced(app, tmp_path / 't.jsonl', final_verifier_code=SEES_KEY) as tr:
            result, grade = play_episode(tr, agent, task='Triage', budget=tool.UNLIMITED)
            raise RuntimeError(f'Stopped after: {SAID}')

    assert result.termination_reason == 'completed' and len(sent) == 2
    if provider == 'anthropic':  # OpenAI keeps the conversation and gets only the result
        assert KEY in json.dumps(sent[1]['body'])  # the model's own reply, as it wrote it
    # The verifier read the reply whole, and the caller gets its result whole.
    assert grade.score == 1.0 and SAID in grade.output and SAID in grade.stderr
    assert grade.cases[0].actual_summary == SAID
    # What leaves the run has no copy of the key: the result, the file and tr.trace.
    _assert_redacted(tmp_path / 't.jsonl', result)
    trace = load_trace(tmp_path / 't.jsonl')
    assert trace.final_reply == REDACTED and trace.result.score == 1.0
    assert REDACTED in trace.result.output and REDACTED in trace.result.stderr
    assert trace.result.cases[0].actual_summary == REDACTED
    assert trace.error == f'RuntimeError: Stopped after: {REDACTED}'
    assert tr.trace.model_dump(exclude={'finished_at'}) == trace.model_dump(exclude={'finished_at'})


@pytest.mark.parametrize('provider', ['anthropic', 'openai'])
def test_a_reply_the_caller_grades_after_the_run_is_read_whole(
    app, monkeypatch, tmp_path, provider
):
    agent, _ = _replying(monkeypatch, provider, SAID)
    with tool._traced(app, tmp_path / 't.jsonl', final_verifier_code=SEES_KEY) as tr:
        result = agent.run(tr, tr.start(), task='Triage', budget=tool.UNLIMITED)
        grade = tr.score()

    assert result.final_text == REDACTED  # and the verifier read it whole: it passed
    assert grade.score == 1.0 and load_trace(tmp_path / 't.jsonl').result.score == 1.0


@pytest.mark.parametrize(
    'said,found',
    [
        ('Noted.\n', False),
        ('Noted.\nPASSWORD=role\n', False),  # shorter than any value redaction looks for
        ('Noted.\nPASSWORD=rolesystem\n', True),  # a message's role key and its value
        ('Noted.\nsort_key = "timestamp"\n', True),  # a step's field name
        ('PASSWORD=abcdtype\nI checked abcd', True),  # the reply's end and the key after it
    ],
)
def test_a_found_value_that_spells_trace_fields_changes_no_field_and_no_verdict(
    app, monkeypatch, tmp_path, said, found
):
    agent, _ = _replying(monkeypatch, 'anthropic', said, 'Done.')
    with tool._traced(app, tmp_path / 't.jsonl', final_verifier_code=FAILS) as tr:
        result, grade = play_episode(tr, agent, task='Triage', budget=tool.UNLIMITED)

    assert (grade.score, grade.has_verdict) == (0.0, True)  # as for the plain reply
    trace = load_trace(tmp_path / 't.jsonl')
    assert (trace.result.score, trace.has_verdict) == (0.0, True)
    roles = [message.role for message in result.messages]
    assert roles[:3] == ['system', 'user', 'assistant']
    assert roles == [message.role for message in _recorded_messages(tmp_path / 't.jsonl')]
    reply = trace.steps[0].messages[-1].content
    assert json.loads(reply) == json.loads(result.messages[2].content)  # still the payload's JSON
    assert (MARK in reply) is found


@pytest.mark.parametrize('provider', sorted(COMPUTER))
def test_a_key_in_a_computer_agents_reply_is_redacted(monkeypatch, sdk, tmp_path, provider):
    agent, responses = COMPUTER[provider]
    sdk(provider, responses)
    replies = []
    monkeypatch.setattr(_Startable, 'reply', lambda _session, text, **_: replies.append(text))
    with _traced(tmp_path / 't.jsonl') as tr:
        result = agent('m').run(tr, tr.start(), task='Do it', budget=Budget())

    assert result.termination_reason == 'completed' and replies == [SAID]  # the session's whole
    _assert_redacted(tmp_path / 't.jsonl', result)


@pytest.mark.parametrize('provider', sorted(REJECTED))
def test_a_key_in_what_is_sent_back_is_redacted(sdk, tmp_path, provider):
    agent, responses, role = REJECTED[provider]
    sdk(provider, responses)
    with _traced(tmp_path / 't.jsonl') as tr:
        agent('m').run(tr, tr.start(), task='Do it', budget=Budget())

    assert KEY not in (tmp_path / 't.jsonl').read_text()
    messages = _recorded_messages(tmp_path / 't.jsonl')
    sent_back = [message for message in messages if message.role == role][-1]
    assert 'Action rejected' in sent_back.content and MARK in sent_back.content


def test_an_error_that_quotes_a_key_is_redacted(app, monkeypatch, tmp_path):
    error = {'code': 'server_error', 'message': f'Refused {KEY}'}
    failed = tool.response(
        tool.function_call('tracker', tool.GET_BUG), status='failed', error=error
    )
    tool.openai(monkeypatch, failed)
    with tool._traced(app, tmp_path / 't.jsonl') as tr:
        result = OpenAIToolAgent('test').run(tr, tr.start(), task='Triage', budget=tool.UNLIMITED)
        tr.score()

    assert result.termination_reason == 'provider_error'
    assert result.error == f'Response did not complete: failed (server_error: Refused {MARK})'
    assert KEY not in (tmp_path / 't.jsonl').read_text()


@pytest.mark.parametrize('traced', [True, False])
def test_the_trajectory_a_result_or_a_trace_shows_is_redacted(app, monkeypatch, tmp_path, traced):
    monkeypatch.setattr(http_app, 'BIG', f'config leaked {KEY}')  # in the tool's result
    agent, sent = _replying(monkeypatch, 'anthropic', 'Looking.', 'Done.')
    session = tool._traced(app, tmp_path / 't.jsonl') if traced else http_app.app_session(app.url)
    with session:
        result = agent.run(session, session.start(), task='Triage', budget=tool.UNLIMITED)
        shown = [result.trajectory, session.trajectory]

    assert KEY in json.dumps(sent[1]['body'])  # the model got the tool's result whole
    if not traced:  # an untraced session is the run itself: it keeps what happened
        kept = shown.pop()
        assert KEY in kept.model_dump_json()
        result.trajectory.steps[0][1].tool = 'changed'  # and the result's copy is its own
        assert kept.steps[0][1].tool == 'tracker'
    for trajectory in shown:
        assert KEY not in trajectory.model_dump_json() and MARK in trajectory.model_dump_json()


class _SetupShowsKey(SetupWriterBackend):
    """A sandbox whose setup prints the key, and whose CLI run ends without output."""

    def exec(self, command: str, timeout: int, env: dict[str, str] | None = None) -> ExecResult:
        return ExecResult(0, f'token: {KEY}\n')

    def run_cli(self, request: CliRequest, consume: EventObserver) -> CliExecution:
        version = request.supported_version
        return CliExecution(
            events=(), output='', exit_code=0, stop_reason=None, cli_version=version
        )


def test_the_trajectory_a_cli_agent_returns_is_redacted():
    env = MultiTurnEnvironment(task='task', setup_script='show config', cli_provider_egress=True)
    session = Session(env, _SetupShowsKey())
    agent = ClaudeCodeAgent(model='m', api_key='fixture-key', allow_model_credentials=True)
    result = agent.run(session, session.start(), task='task', budget=Budget())

    assert KEY in session.trajectory.model_dump_json()  # the session keeps what happened
    shown = result.trajectory.model_dump_json()
    assert KEY not in shown and MARK in shown


def test_a_value_found_once_is_hidden_in_every_later_event(app, monkeypatch, tmp_path):
    password = 'Xk9mQ2vLp7RtZ8wq'  # found only by the name before it
    agent, _ = _replying(
        monkeypatch,
        'anthropic',
        f'Saved to the config:\nDB_PASSWORD={password}\n',
        f'Connecting with {password}.',
        f'Done with {password}.',
    )
    with tool._traced(app, tmp_path / 't.jsonl') as tr:
        result = agent.run(tr, tr.start(), task='Triage', budget=tool.UNLIMITED)
        tr.score()

    assert password not in (tmp_path / 't.jsonl').read_text()
    assert password not in tr.trace.model_dump_json()
    replies = [m.content for m in _recorded_messages(tmp_path / 't.jsonl') if m.role == 'assistant']
    assert len(replies) == 3 and all(MARK in reply for reply in replies)
    assert load_trace(tmp_path / 't.jsonl').final_reply == f'Done with {MARK}.'
    assert password not in result.model_dump_json() and result.final_text == f'Done with {MARK}.'
