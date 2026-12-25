"""Tests for the turns a trace's summary counts in CLI runs, and what it reads to count them."""

import json
import tracemalloc
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym.models import Action
from deepgym.traces import TraceSummary, cli_turns, load_trace, read_summary, write_trace
from tests.test_cli_turns import CLAUDE_RUN, CODEX_RUN, _answer, _call, _result, _said
from tests.test_scanners import _step, _trace

LONG = 'x' * 5_000_000
# It ended, went on when a background task reported back, and ended on a reply no message said.
RESUMED_RUN = [
    _said('text', 'text', 'Started the import.'),
    _result('Started the import.'),
    _call('c', 'Bash', {'command': 'wc -l rows.csv'}),
    _answer('c', '3 rows.csv'),
    _result('Imported 3 rows.'),
]
RUNS = {'claude': CLAUDE_RUN, 'codex': CODEX_RUN, 'resumed': RESUMED_RUN}


def _run(*events: dict) -> Action:
    return Action(action_type='cli', content='claude -p', events=events)


def _write(folder: Path, *actions: Action, output: str = 'done') -> Path:
    """Write a trace with one step per action, each of which printed *output*."""
    steps = [_step(index, action, output) for index, action in enumerate(actions, 1)]
    return write_trace(_trace('cli', *steps), folder / 'cli.jsonl')


def _peak(path: Path) -> float:
    """The most memory reading *path*'s summary holds at once, in sizes of the file."""
    read_summary(path)  # what a first call loads for good is not the file's
    tracemalloc.start()
    try:
        read_summary(path)
        return tracemalloc.get_traced_memory()[1] / path.stat().st_size
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize(
    'events',
    [
        pytest.param(run[:end], id=f'{name}_{end}')
        for name, run in RUNS.items()
        for end in range(len(run) + 1)
    ],
)
def test_a_summary_counts_the_turns_a_run_has_wherever_it_ended(
    tmp_path: Path, events: list[dict]
) -> None:
    path = _write(tmp_path, _run(*events))

    summary = read_summary(path)

    assert summary.cli_turns == len(cli_turns.cli_turns(events))
    assert summary == TraceSummary.of(load_trace(path))


def test_the_turns_of_every_run_in_a_trace_add_up(tmp_path: Path) -> None:
    summary = read_summary(_write(tmp_path, _run(*CLAUDE_RUN), _run(), _run(*RESUMED_RUN)))

    assert (summary.steps, summary.cli_turns) == (3, 5 + 0 + 3)


@pytest.mark.parametrize(
    'write',
    [lambda record: json.dumps(json.loads(record)) + '\n', lambda record: record + '\r\n'],
    ids=['with_spaces_as_schema_1_0', 'windows_line_ends'],
)
def test_a_run_counts_its_turns_however_its_records_are_written(
    tmp_path: Path, write: Callable[[str], str]
) -> None:
    observed = _call('call-9', 'Note', {'thought': 'x', 'observation': 'y'})
    path = _write(tmp_path, _run(*CLAUDE_RUN), _run(observed, *CODEX_RUN))
    path.write_bytes(''.join(map(write, path.read_text().splitlines())).encode())

    summary = read_summary(path)

    assert (summary.steps, summary.cli_turns) == (2, 5 + 5)
    assert summary == TraceSummary.of(load_trace(path))


@pytest.mark.parametrize(
    ('given', 'written'),
    [
        ({'thought': 'x', 'observation': {'content': 'y'}}, None),
        ({'query': 'HALF'}, (b'"HALF"', b'"\\ud83d"')),
        ({'query': 'LONG'}, (b'"LONG"', b'9' * 5000)),
        ({'query': 'DEEP'}, (b'"DEEP"', b'[' * 230 + b']' * 230)),
    ],
    ids=['observation_key', 'half_a_character', 'long_number', 'nested_deep'],
)
def test_a_run_pydantic_does_not_read_in_part_is_read_whole(
    tmp_path: Path, given: dict, written: tuple[bytes, bytes] | None
) -> None:
    """An event with an observation key of its own, or JSON only the json module reads."""
    path = _write(tmp_path, _run(_call('call-9', 'Note', given), *CLAUDE_RUN))
    if written is not None:
        path.write_bytes(path.read_bytes().replace(*written))

    summary = read_summary(path)

    assert (summary.steps, summary.cli_turns) == (1, 6)
    assert summary == TraceSummary.of(load_trace(path))


def test_a_summary_parses_no_more_of_a_run_than_its_events(tmp_path: Path) -> None:
    """A run's output is its events again, as text. The file, its events' part and what that
    parses to are twice the file; a copy of the record, or its output parsed, is more."""
    read = _call('call-9', 'Read', {'file_path': 'rows.csv'})
    path = _write(tmp_path, _run(read, _answer('call-9', LONG)), output=LONG)

    assert _peak(path) < 2.2


def test_a_summary_copies_no_step_it_only_counts(tmp_path: Path) -> None:
    """Neither a step of another kind, long before its observation and in it, nor a CLI run
    after one: the trace has no turns by then."""
    write = Action(action_type='write_file', path='rows.csv', content=LONG)
    path = _write(tmp_path, write, _run(_answer('call-9', LONG)), output=LONG)

    assert _peak(path) < 1.1
    assert read_summary(path) == TraceSummary.of(load_trace(path))


def test_a_summary_does_not_read_what_came_back_from_a_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write(tmp_path, _run(*CLAUDE_RUN))
    read = []
    monkeypatch.setattr(cli_turns, '_answer', lambda content: read.append(content) or '')

    assert (read_summary(path).cli_turns, read) == (5, [])
