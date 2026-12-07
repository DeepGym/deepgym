"""What a traced CLI run writes as an event must read back from a store: the deepest event
it accepts does, and a line one level deeper stays in the output as text."""

import base64
from pathlib import Path

import pytest
from pydantic import ValidationError

from deepgym import cli_runtime
from deepgym.cli_runtime import EVENT_NESTING, CliExecution
from deepgym.json_walk import nesting
from deepgym.session import SandboxBackend
from deepgym.traces import Trace, load_trace
from tests.test_cli_runtime import request
from tests.test_sandboxes import _USERS, FakeSandbox
from tests.test_traces_agents import make_trace


def _line(levels: int) -> str:
    """An event nesting *levels* deep: an object around lists, with a value at the bottom."""
    return '{"type": "assistant", "a": ' + '[' * (levels - 1) + '1' + ']' * (levels - 1) + '}'


def _traced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: str
) -> tuple[CliExecution, Path]:
    """A traced CLI run whose CLI prints *line*, and where its trace was written."""
    packet = {
        'data': base64.b64encode(f'{line}\n'.encode()).decode(),
        'status': {'exit_code': 0, 'stop_reason': None},
        'started': True,
    }
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: packet)
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    with make_trace(tmp_path / 'episode.jsonl', backend) as traced:
        traced.start()
        execution = traced.run_cli(request(), lambda event: None)
    return execution, traced.path


def _as_a_store_reads(path: Path) -> Trace:
    return Trace.model_validate_json(load_trace(path).model_dump_json())


def test_the_deepest_event_accepted_reads_back_from_a_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, path = _traced(tmp_path, monkeypatch, _line(EVENT_NESTING))

    events = [event for step in _as_a_store_reads(path).steps for event in step.action.events]
    assert [nesting(event) for event in events] == [EVENT_NESTING]


def test_a_line_one_level_deeper_stays_in_the_output_as_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    line = _line(EVENT_NESTING + 1)

    execution, path = _traced(tmp_path, monkeypatch, line)

    assert execution.events == () and line in execution.output
    assert [step.action.events for step in _as_a_store_reads(path).steps] == [()]


def test_one_level_deeper_as_an_event_would_not_read_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bound is the deepest that reads back, not a level less."""
    monkeypatch.setattr(cli_runtime, 'EVENT_NESTING', EVENT_NESTING + 1)

    _, path = _traced(tmp_path, monkeypatch, _line(EVENT_NESTING + 1))

    with pytest.raises(ValidationError, match='recursion limit exceeded'):
        _as_a_store_reads(path)
