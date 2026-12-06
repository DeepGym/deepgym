"""A token glued right after a key detection finds is hidden in what a tool agent or a
computer-use agent leaves: its result, its trajectory and every step of its trace. The token
looks like one only once the key before it is hidden (its prefix then starts a word), so
detection reads the hidden texts again; the verifier still reads the reply whole."""

from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym.agents import Budget
from deepgym.redaction import MARK
from deepgym.traces import load_trace
from tests import http_app
from tests.agents import test_api as tool
from tests.agents.test_computer import _Startable, _traced
from tests.agents.test_trace_redaction import _replying, computer
from tests.http_app import App
from tests.test_redaction_glued import AWS, GITHUB

SAID = f'I will use {AWS}{GITHUB} here.'
REDACTED = f'I will use {MARK}{MARK} here.'
BARE = GITHUB[4:]  # the token's part after its prefix: no copy may show it


@pytest.mark.parametrize('provider', ['anthropic', 'openai'])
def test_a_tool_agent_hides_a_glued_token_in_its_result_and_trace(
    app: App, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, provider: str
) -> None:
    monkeypatch.setattr(http_app, 'BIG', f'config leaked {AWS}{GITHUB}')  # the tool's result
    agent, _ = _replying(monkeypatch, provider, SAID, SAID)
    with tool._traced(app, tmp_path / 't.jsonl') as tr:
        result = agent.run(tr, tr.start(), task='Triage', budget=tool.UNLIMITED)
        tr.score()

    copies = {
        'trace file': (tmp_path / 't.jsonl').read_text(),
        'trace': tr.trace.model_dump_json(),
        'result': result.model_dump_json(),
        'trajectory': result.trajectory.model_dump_json(),
    }
    assert [name for name, copy in copies.items() if BARE in copy] == []
    assert result.final_text == REDACTED == load_trace(tmp_path / 't.jsonl').final_reply
    assert f'config leaked {MARK}{MARK}' in copies['trajectory']


@pytest.mark.parametrize('provider', ['anthropic', 'openai'])
def test_a_computer_use_step_hides_a_glued_token(
    monkeypatch: pytest.MonkeyPatch,
    sdk: Callable[[str, list[dict]], object],
    tmp_path: Path,
    provider: str,
) -> None:
    agent, responses = computer(SAID)[provider]
    sdk(provider, responses)
    monkeypatch.setattr(_Startable, 'reply', lambda _session, text, **_: None)
    with _traced(tmp_path / 't.jsonl') as tr:
        result = agent('m').run(tr, tr.start(), task='Do it', budget=Budget())

    (step,) = load_trace(tmp_path / 't.jsonl').steps
    said = step.messages[-1]
    assert step.action.action_type == 'click' and said.role == 'assistant'
    assert REDACTED in said.content and BARE not in step.model_dump_json()
    assert BARE not in (tmp_path / 't.jsonl').read_text()
    assert BARE not in result.model_dump_json() and result.final_text == REDACTED
