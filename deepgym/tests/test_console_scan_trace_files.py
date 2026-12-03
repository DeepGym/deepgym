"""Tests for scans on the traces the trace files hold, alone or with the database."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym.console import record_episode
from deepgym.console.episode_store import read_held_traces
from deepgym.console.trace_index import TraceIndex
from deepgym.console.trace_source import merge_sources, unreadable_files, whole_traces
from deepgym.traces import load_trace, write_trace
from tests.console_client import make_client
from tests.test_console_traces import ECHO, _record
from tests.test_dataset import _trace
from tests.trace_samples import BAD_STEP

SECOND = {'kind': 'pattern', 'name': 'second', 'patterns': [{'regex': '^x$', 'message': 'is x'}]}
"""Matches the second step's action alone, which a copy cut short after the first lacks."""


@pytest.fixture()
def db(tmp_path: Path) -> Path:
    return tmp_path / 'console.db'


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    return make_client(tmp_path)


def test_a_trace_file_replaced_since_the_scan_is_not_read_as_the_trace_it_held(
    db: Path, tmp_path: Path
) -> None:
    _record(db, _trace('t2', 'b'))
    write_trace(_trace('t1'), tmp_path / 'traces' / 't1.jsonl')
    scan = TraceIndex(tmp_path / 'traces').scan()
    merged = merge_sources(read_held_traces(db), scan, load_trace)

    traces, failed = whole_traces(merged, scan, lambda path: _trace('t9'))

    assert (list(merged.files), list(traces)) == (['t1'], ['t2'])
    assert {trace_id: str(problem) for trace_id, problem in failed.items()} == {
        't1': 'the file now holds trace t9'
    }
    assert unreadable_files(scan, merged, failed) == 1


def test_scan_reads_a_trace_only_a_trace_file_holds(
    client: TestClient, db: Path, tmp_path: Path
) -> None:
    _record(db, _trace('db'))
    write_trace(_trace('file'), tmp_path / 'traces' / 'file.jsonl')
    only_file = {'scanners': [ECHO], 'trace_ids': ['file'], 'write_labels': True}

    every = client.post('/api/scans', json={'scanners': [ECHO]})
    named = client.post('/api/scans', json=only_file)

    assert (every.status_code, named.status_code) == (200, 200)
    assert every.json()['traces'] == ['db', 'file']  # the database's traces, then the files'
    assert named.json()['traces'] == ['file']
    assert [finding['quote'] for finding in named.json()['findings']] == ['echo']
    (label,) = client.get('/api/traces/file').json()['labels']
    assert label['group_id'] == named.json()['run_id']


def test_scan_reads_the_copy_of_a_trace_that_got_furthest(
    client: TestClient, db: Path, tmp_path: Path
) -> None:
    finished = _trace('t1')
    cut_short = {'steps': finished.steps[:1], 'result': None, 'finished_at': None}
    _record(db, finished.model_copy(update=cut_short))
    write_trace(finished, tmp_path / 'traces' / 't1.jsonl')

    report = client.post('/api/scans', json={'scanners': [SECOND]}).json()

    assert report['traces'] == ['t1']
    assert [(finding['trace_id'], finding['step']) for finding in report['findings']] == [('t1', 2)]


def test_scan_leaves_out_a_trace_whose_console_and_file_copies_disagree(
    client: TestClient, db: Path, tmp_path: Path
) -> None:
    episode = record_episode(_trace('t1'), db_path=db)
    _record(db, _trace('t2', 'b'))
    write_trace(_trace('t1', command='echo other'), tmp_path / 'traces' / 't1.jsonl')

    scanned = client.post('/api/scans', json={'scanners': [ECHO]})
    named = client.post('/api/scans', json={'scanners': [ECHO], 'trace_ids': ['t1', 't2']})

    assert scanned.status_code == 200
    assert scanned.json()['traces'] == ['t2']
    (conflict,) = scanned.json()['conflicts']
    assert [conflict[name] for name in ('trace_id', 'reason', 'episodes', 'sources')] == [
        't1',
        'copies_disagree',
        [episode],
        ['console', 'file'],
    ]
    assert [conflict] == client.get('/api/traces').json()['conflicts']
    assert (named.status_code, named.json()['detail']) == (409, conflict['detail'])


def test_scan_counts_the_trace_files_it_cannot_read(
    client: TestClient, db: Path, tmp_path: Path
) -> None:
    _record(db, _trace('t1'))
    path = write_trace(_trace('only'), tmp_path / 'traces' / 'only.jsonl')
    with path.open('a', encoding='utf-8') as file:
        file.write(BAD_STEP)  # the trace list shows it from its summary
    no_summary = json.dumps({'event': 'start', 'trace_id': 'x'}) + '\n'
    (tmp_path / 'traces' / 'broken.jsonl').write_text(no_summary)

    scanned = client.post('/api/scans', json={'scanners': [ECHO]})
    named = client.post('/api/scans', json={'scanners': [ECHO], 'trace_ids': ['only']})

    assert scanned.status_code == 200
    assert (scanned.json()['traces'], scanned.json()['unreadable_files']) == (['t1'], 2)
    assert (named.status_code, named.json()['detail']) == (
        422,
        "Traces ['only'] could not be read in full",
    )


def test_scan_counts_a_file_left_out_of_a_merge_because_it_does_not_read(
    client: TestClient, db: Path, tmp_path: Path
) -> None:
    _record(db, _trace('t1'))
    path = write_trace(_trace('t1'), tmp_path / 'traces' / 't1.jsonl')
    with path.open('a', encoding='utf-8') as file:
        file.write(BAD_STEP)

    scanned = client.post('/api/scans', json={'scanners': [ECHO]}).json()

    # The console's copy is scanned; the file that might hold more of the run is counted.
    assert (scanned['traces'], scanned['unreadable_files']) == (['t1'], 1)
