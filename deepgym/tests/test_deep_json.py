"""JSON a verifier, a policy or code in a sandbox wrote, nested too deep to read, is text that
isn't JSON where it is read: never a crash."""

import base64

import pytest

from deepgym import DeepGym, cli_runtime
from deepgym.agents.api import _arguments
from deepgym.cli_runtime import EVENT_NESTING
from deepgym.exceptions import VerifierError
from deepgym.json_reading import read_json, read_json_cut
from deepgym.json_redaction import redact_output
from deepgym.models import Action, MultiTurnEnvironment
from deepgym.redaction import redactor
from deepgym.screen import observed_models
from deepgym.session import SandboxBackend, _never_sent, _signals_done
from deepgym.tools import redact
from deepgym.traces.schema import TraceMessage
from tests.test_cli_runtime import request
from tests.test_sandboxes import _USERS, FakeSandbox

DEEP = '{"a": ' + '[' * 1_000_000 + ']' * 1_000_000 + '}'
"""A JSON line a million levels deep: Python's reader raises RecursionError on it. From Python 3.14
on it reads as deep as the stack allows, 100,000 levels with 16 MB."""
PRINTS_DEEP = """print('{"a": ' + '[' * 1_000_000 + ']' * 1_000_000 + '}')\n"""
"""A verifier that prints DEEP without reading the agent's output."""
PRINTS_ANSWER = 'print(open("answer.txt").read())\n'
"""A verifier that prints the agent's answer.txt: what it prints came from the agent."""
WRITES_DEEP = Action(action_type='write_file', path='answer.txt', content=DEEP)


@pytest.fixture(scope='module')
def dg() -> DeepGym:
    return DeepGym(mode='local')


def test_read_json_refuses_deep_nesting_as_text_that_is_not_json() -> None:
    with pytest.raises(ValueError, match='nested too deep to read'):
        read_json(DEEP)
    assert read_json('{"a": [1]}') == {'a': [1]}


@pytest.mark.parametrize('reads', [True, False], ids=['after_the_read', 'before'])
def test_a_step_verifier_that_prints_a_deep_line(dg: DeepGym, reads: bool) -> None:
    """After it read the agent's output, the step's judged 0; before, no verdict."""
    code = PRINTS_ANSWER if reads else PRINTS_DEEP
    env = MultiTurnEnvironment(task='t', max_steps=2, step_verifier_code=code)
    with dg.session(env) as session:
        session.start()
        if not reads:
            with pytest.raises(VerifierError):
                session.step(WRITES_DEEP)
            return
        step = session.step(WRITES_DEEP)

    assert (step.reward, session.step_verdict['error_type']) == (0.0, 'solution_error')


@pytest.mark.parametrize('reads', [True, False], ids=['after_the_read', 'before'])
def test_a_final_verifier_that_prints_a_deep_line(dg: DeepGym, reads: bool) -> None:
    """After it read the agent's output, the agent's judged 0; before, no verdict."""
    code = PRINTS_ANSWER if reads else PRINTS_DEEP
    env = MultiTurnEnvironment(task='t', max_steps=2, final_verifier_code=code)
    with dg.session(env) as session:
        session.start()
        session.step(WRITES_DEEP)
        if not reads:
            with pytest.raises(VerifierError):
                session.score()
            return
        result = session.score()

    assert (result.has_verdict, result.score, result.error_type) == (True, 0.0, 'solution_error')


def test_a_deep_line_in_the_agents_output_is_no_done_signal() -> None:
    assert _signals_done(DEEP) is False
    assert _signals_done(f'{DEEP}\nDONE') is True


def test_a_deep_runner_record_does_not_show_a_request_never_sent() -> None:
    assert _never_sent(DEEP) is False


def test_deep_function_call_arguments_stay_text() -> None:
    assert _arguments(DEEP) == DEEP


def test_a_deep_line_of_cli_output_is_kept_as_text() -> None:
    assert redact_output(DEEP, redactor(())) == DEEP


@pytest.mark.parametrize('levels', [300, 2000, 1_000_000])
def test_a_deep_cli_event_counts_but_is_kept_as_text(
    monkeypatch: pytest.MonkeyPatch, levels: int
) -> None:
    """A line nested deeper than a kept event may go, than Python's stack or than JSON
    reading goes reaches the run's observer cut short, and stays in the output as text."""
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    deep = '{"a": ' + '[' * levels + ']' * levels + '}'
    raw = f'{deep}\n{{"type": "assistant", "text": "hi"}}\n'.encode()
    packet = {
        'data': base64.b64encode(raw).decode(),
        'status': {'exit_code': 0, 'stop_reason': None},
        'started': True,
    }
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: packet)
    observed: list[object] = []

    result = backend.run_cli(request(), observed.append)

    assert observed == [read_json_cut(deep, EVENT_NESTING), {'type': 'assistant', 'text': 'hi'}]
    assert result.events == ({'type': 'assistant', 'text': 'hi'},)
    assert deep in result.output


def test_a_deep_tool_record_is_redacted_as_text() -> None:
    assert redact(DEEP, []) == DEEP


def test_a_deep_assistant_message_names_no_model() -> None:
    message = TraceMessage(role='assistant', content=DEEP)
    assert observed_models('anthropic-tool', messages=[message]) == (None,)
