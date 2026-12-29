"""JSON a verifier, a policy or code in a sandbox wrote, nested too deep to read, is text that
isn't JSON where it is read: never a crash."""

import base64
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym import DeepGym, cli_runtime
from deepgym.agents.api import _arguments
from deepgym.benchmark_envs import _coerce_json_list
from deepgym.cli_runtime import EVENT_NESTING
from deepgym.exceptions import VerifierError
from deepgym.factory.builder_gate import name_image
from deepgym.file_listing import parse_listing
from deepgym.integrations.hf import environment_from_dict
from deepgym.json_reading import read_json, read_json_cut
from deepgym.json_redaction import redact_output
from deepgym.json_walk import nesting
from deepgym.models import Action, MultiTurnEnvironment
from deepgym.redaction import redactor
from deepgym.rubric import JudgeError, Rubric, RubricError, reply_json
from deepgym.screen import observed_models
from deepgym.secret_finding import MARK
from deepgym.session import SandboxBackend, _never_sent, _signals_done
from deepgym.tools import redact
from deepgym.traces.schema import TraceMessage
from tests.test_cli_runtime import request
from tests.test_json_walk import IN_LISTS_OR_OBJECTS, LEVELS, SECRET, nested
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


@IN_LISTS_OR_OBJECTS
def test_read_json_refuses_deep_nesting_as_text_that_is_not_json(level: str) -> None:
    """Until 3.13, Python itself gives up a little earlier (3.10 and 3.11 at 1,000 levels)."""
    for levels in (10_001, 1_000_000):
        with pytest.raises(ValueError, match='nested too deep to read'):
            read_json(nested(level, levels, 'x'))
    levels = 10_000 if sys.version_info >= (3, 14) else 900
    assert nesting(read_json(nested(level, levels, 'x'))) == levels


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


@IN_LISTS_OR_OBJECTS
@pytest.mark.parametrize('levels', LEVELS)
def test_a_deep_line_of_cli_output_hides_the_credential(levels: int, level: str) -> None:
    line = nested(level, levels, SECRET)
    said = redact_output(line, redactor((SECRET,)))
    assert said.replace(': ', ':') == line.replace(SECRET, MARK).replace(': ', ':')


@pytest.mark.parametrize(
    ('level', 'levels'),
    [('[]', 300), ('[]', 2000), ('{"a": }', 50_000), ('[]', 1_000_000)],
)
def test_a_deep_cli_event_counts_but_is_kept_as_text(
    monkeypatch: pytest.MonkeyPatch, level: str, levels: int
) -> None:
    """A line nested deeper than a kept event may go, than Python's stack or than JSON
    reading goes reaches the run's observer cut short, and stays in the output as text."""
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    deep = f'{{"a": {nested(level, levels, "x")}}}'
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


def _hub_row(version: str, field: str) -> Callable[[str], object]:
    """The reader of a Hub dataset's row in schema *version* that has the text in *field*."""
    row = {'schema_version': version, 'task': 't', 'verifier_code': 'return 1.0'}
    return lambda text: environment_from_dict({**row, field: text})


@pytest.mark.parametrize(
    ('read', 'refusal'),
    [
        pytest.param(reply_json, JudgeError, id='a_judge_models_reply'),
        pytest.param(Rubric.load, RubricError, id='a_rubric'),
        pytest.param(parse_listing, ValueError, id='a_file_listing'),
        pytest.param(_hub_row('1.0', 'test_cases'), ValueError, id='test_cases_of_a_hub_row'),
        pytest.param(_hub_row('2.0', 'environment'), ValueError, id='a_hub_row'),
    ],
)
def test_deep_text_gets_the_error_for_what_is_not_json(
    read: Callable[[str], object], refusal: type[Exception]
) -> None:
    with pytest.raises(refusal):
        read(DEEP)


def test_a_deep_list_in_a_benchmark_row_stays_text() -> None:
    assert _coerce_json_list(f'[{DEEP}]') == [f'[{DEEP}]']


def test_deep_metadata_that_an_agent_wrote_is_left_for_the_checks(tmp_path: Path) -> None:
    metadata = tmp_path / 'gym/metadata.json'
    metadata.parent.mkdir()
    metadata.write_text(DEEP)

    name_image(tmp_path, 'mine')

    assert metadata.read_text() == DEEP


def test_metadata_that_cannot_be_written_back_stays_as_it_was(tmp_path: Path) -> None:
    metadata = tmp_path / 'gym/metadata.json'
    metadata.parent.mkdir()
    metadata.write_text(before := f'{{"a": {nested("[]", 5_000, "x")}}}')

    name_image(tmp_path, 'mine')

    if sys.version_info < (3, 13):  # 3.12 reads 9,997 levels and writes 994 of them with an indent
        assert metadata.read_text() == before
    else:
        assert read_json(metadata.read_text())['image'] == 'mine'


def test_a_deep_assistant_message_names_no_model() -> None:
    message = TraceMessage(role='assistant', content=DEEP)
    assert observed_models('anthropic-tool', messages=[message]) == (None,)
