"""The demo seed fills a folder with real local runs: QA reports, runs and traces."""

import json
import os
import sys
from pathlib import Path

import pytest

from deepgym.console.db import connect
from deepgym.console.episode_store import EpisodeStore
from deepgym.console.run_store import RunStore
from deepgym.traces import load_trace, write_trace
from tests.trace_samples import graded_trace, unjudged_trace

scripts_dir = Path(__file__).resolve().parent.parent / 'scripts'
if str(scripts_dir) not in sys.path:
    sys.path.insert(0, str(scripts_dir))

import console_demo  # noqa: E402
from console_demo import (  # noqa: E402
    DRILL,
    FIXTURE,
    FIXTURE_AGENT,
    load_recorded,
    main,
    seed,
)

GYMS = ['coin_change', 'reverse_string']
CONTROLS = {'reference': True, 'empty': False, 'shortcut': False}
"""Each QA control, and whether its answer must pass."""


def test_seed_records_controls_a_no_verdict_drill_and_the_fixture(tmp_path: Path) -> None:
    lines = list(seed(tmp_path, GYMS))

    reports = [json.loads(path.read_text('utf-8')) for path in (tmp_path / 'qa').glob('*.json')]
    runs = RunStore(tmp_path / 'console.db').page({}, 0, None).runs
    traces = [load_trace(path) for path in (tmp_path / 'traces').glob('*.jsonl')]
    # One line per gym, then the drill, the fixture and the totals.
    assert len(lines) == len(GYMS) + 3
    assert {qa['environment']: qa['status'] for qa in reports} == dict.fromkeys(GYMS, 'pass')
    # A run per control. The drill's has no verdict, so it is stored but not listed.
    assert len(runs) == len(GYMS) * len(CONTROLS)
    expected = sorted((control == 'reference', passes) for control, passes in CONTROLS.items())
    for gym in GYMS:
        # Of the gym's runs only the reference's passed.
        outcomes = sorted((run.reference, run.passed) for run in runs if run.environment == gym)
        assert outcomes == expected
    # The stalled verifier leaves its run with no score and no verdict: never a 0, never a fail.
    with connect(tmp_path / 'console.db') as conn:
        drill = conn.execute(
            'SELECT score, passed, error_type FROM runs WHERE environment = ?', (DRILL,)
        ).fetchall()
    assert [tuple(row) for row in drill] == [(None, None, 'timeout')]
    # A scored answer is a run and nothing else, so no page lists it twice: the one trace is the
    # fixture's, and the totals say so.
    (fixture,) = traces
    assert (fixture.provenance.env.name, fixture.provenance.agent.name) == (FIXTURE, FIXTURE_AGENT)
    assert fixture.result is not None and fixture.result.passed
    assert f'{len(runs)} runs, {len(reports)} QA reports and 1 trace, ' in lines[-1]
    # The computer-use fixture says what it is in both its gym name and its agent name, in
    # different words: a row that shows both must not read as the same label twice.
    assert 'demo fixture' in FIXTURE and 'demo' in FIXTURE_AGENT
    assert 'demo fixture' not in FIXTURE_AGENT


def test_seed_replays_recorded_episodes_in_place_of_the_fixture(tmp_path: Path) -> None:
    named = write_trace(graded_trace(), tmp_path / 'logs' / 'graded.jsonl')
    unnamed = write_trace(unjudged_trace(), tmp_path / 'logs' / 'unjudged.jsonl')
    out = tmp_path / 'out'

    recorded = load_recorded([(named, 'A real run'), (unnamed, '')], out)
    lines = list(seed(out, [], recorded=recorded))

    # No gym was asked for: the drill, a line per recorded episode and the totals.
    assert len(lines) == 4
    assert lines[1] == 'A real run: 3 recorded steps from graded.jsonl, score 1.00'
    assert lines[2] == 'write_notes: 3 recorded steps from unjudged.jsonl, no verdict'
    # Each log is copied byte for byte. They are the only traces: the fixture is not played beside
    # a real episode, and the drill is a run alone.
    for log in (named, unnamed):
        assert (out / 'traces' / log.name).read_bytes() == log.read_bytes()
    copied = sorted(path.name for path in (out / 'traces').iterdir())
    assert copied == ['graded.jsonl', 'unjudged.jsonl']
    # Each is stored under the name given, or the log's gym name without one. Only the one
    # with a verdict is listed.
    episodes = EpisodeStore(out / 'console.db').page(None, None, 0, None).episodes
    assert [episode.environment for episode in episodes] == ['A real run']
    with connect(out / 'console.db') as conn:
        stored = dict(conn.execute('SELECT environment, has_verdict FROM episodes'))
    assert stored == {'A real run': True, 'write_notes': False}


def _refused(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *args: str
) -> str:
    """Run the script with *args* and return what it prints as it refuses them.

    The gyms take minutes, so a log must be refused before the first of them runs.
    """
    monkeypatch.setattr(sys, 'argv', ['console_demo.py', *args])
    monkeypatch.setattr(console_demo, 'seed', lambda *_, **__: pytest.fail('the gyms ran'))
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 2
    return capsys.readouterr().err


@pytest.mark.parametrize(
    'text',
    [
        # Its first line passes for the start of a trace, with none of what a trace starts with.
        '{"event":"start"}\n',
        # The same line without its newline: a record cut short is dropped, which leaves nothing.
        '{"event":"start"}',
        'not a trace\n',
    ],
)
def test_a_log_that_does_not_load_as_a_trace_is_refused_before_any_gym_runs(
    text: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / 'out'
    log = tmp_path / 'run.jsonl'
    log.write_text(text, encoding='utf-8')

    said = _refused(monkeypatch, capsys, '--out', str(out), '--trace', str(log), '')

    assert f'error: {log} could not be read as a trace: ' in said
    assert not out.exists()


def test_a_log_that_is_missing_or_may_not_be_read_is_refused_without_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / 'out'
    missing = tmp_path / 'missing.jsonl'
    locked = write_trace(graded_trace(), tmp_path / 'locked.jsonl')
    locked.chmod(0)

    said = _refused(monkeypatch, capsys, '--out', str(out), '--trace', str(missing), '')
    assert f'error: {missing} could not be read as a trace: FileNotFoundError' in said
    # Root reads a file whatever its mode, so there the log is a trace like any other.
    if not os.access(locked, os.R_OK):
        said = _refused(monkeypatch, capsys, '--out', str(out), '--trace', str(locked), '')
        assert f'error: {locked} could not be read as a trace: PermissionError' in said
    assert not out.exists()


def test_two_logs_of_one_file_name_are_refused_before_any_gym_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / 'out'
    first = write_trace(graded_trace(), tmp_path / 'monday' / 'run.jsonl')
    second = write_trace(unjudged_trace(), tmp_path / 'tuesday' / 'run.jsonl')
    logs = ['--trace', str(first), 'Monday', '--trace', str(second), 'Tuesday']

    said = _refused(monkeypatch, capsys, '--out', str(out), *logs)

    # Both would be copied into one traces folder under the name run.jsonl.
    assert f'error: {second} and {first} would both be copied to ' in said
    assert not out.exists()


def test_a_log_named_as_a_trace_the_folder_holds_is_refused_and_overwrites_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / 'out'
    held = write_trace(graded_trace(), out / 'traces' / 'run.jsonl')
    before = held.read_bytes()
    log = write_trace(unjudged_trace(), tmp_path / 'run.jsonl')

    said = _refused(monkeypatch, capsys, '--out', str(out), '--force', '--trace', str(log), '')

    assert f'error: {log} would be copied over {held}' in said
    assert held.read_bytes() == before
