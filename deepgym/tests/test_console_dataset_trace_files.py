"""Tests for dataset builds on the traces the trace files hold, alone or with the database."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym.traces import Trace, write_trace
from tests.console_client import make_client
from tests.test_console_datasets import BUILD, _record
from tests.test_dataset import _trace
from tests.trace_samples import BAD_STEP


@pytest.fixture()
def db(tmp_path: Path) -> Path:
    return tmp_path / 'console.db'


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    return make_client(tmp_path, datasets_dir=tmp_path / 'data' / 'datasets')


def test_build_reads_a_trace_only_a_trace_file_holds(client: TestClient, tmp_path: Path) -> None:
    write_trace(_trace('file'), tmp_path / 'traces' / 'file.jsonl')

    response = client.post('/api/datasets/build', json=BUILD)

    assert response.status_code == 201
    assert response.json()['counts']['kept'] == 1
    (listed,) = client.get('/api/datasets').json()['datasets']
    assert list(listed['manifest']['entries']) == ['file']


def test_build_keeps_the_copy_of_a_trace_that_got_furthest(
    client: TestClient, db: Path, tmp_path: Path
) -> None:
    finished = _trace('t1')
    _record(db, [finished.model_copy(update={'result': None, 'finished_at': None})])
    write_trace(finished, tmp_path / 'traces' / 't1.jsonl')

    counts = client.post('/api/datasets/build', json=BUILD).json()['counts']

    assert (counts['kept'], counts['dropped']) == (1, {})  # the console's copy has no verdict
    assert counts['unread'] == {
        'episode_without_trace': 0,
        'merged_copy': 1,
        'conflicting_copy': 0,
        'unreadable_trace': 0,
    }


def test_build_leaves_out_a_trace_whose_console_and_file_copies_disagree(
    client: TestClient, db: Path, tmp_path: Path
) -> None:
    _record(db, [_trace('t1'), _trace('t2', 'b')])
    write_trace(_trace('t1', command='echo other'), tmp_path / 'traces' / 't1.jsonl')

    built = client.post('/api/datasets/build', json=BUILD).json()

    assert built['counts']['kept'] == 1
    assert built['counts']['unread'] == {
        'episode_without_trace': 0,
        'merged_copy': 0,
        'conflicting_copy': 2,
        'unreadable_trace': 0,
    }
    (conflict,) = built['conflicts']
    assert (conflict['trace_id'], conflict['sources']) == ('t1', ['console', 'file'])
    assert [conflict] == client.get('/api/traces').json()['conflicts']


def test_build_counts_the_trace_files_it_cannot_read(
    client: TestClient, db: Path, tmp_path: Path
) -> None:
    _record(db, [_trace('t1')])
    _write_with_bad_step(_trace('only', 'b'), tmp_path / 'traces' / 'only.jsonl')
    no_summary = json.dumps({'event': 'start', 'trace_id': 'x'}) + '\n'
    (tmp_path / 'traces' / 'broken.jsonl').write_text(no_summary)

    response = client.post('/api/datasets/build', json=BUILD)

    built = response.json()
    assert (built['counts']['kept'], built['unreadable_files']) == (1, 2)
    assert built['counts']['unread']['unreadable_trace'] == 2
    assert str(tmp_path) not in response.text


def _write_with_bad_step(trace: Trace, path: Path) -> None:
    """Write *trace* to *path* as a file that lists from its summary and doesn't read in full."""
    write_trace(trace, path)
    with path.open('a', encoding='utf-8') as file:
        file.write(BAD_STEP)


@pytest.mark.parametrize('stored', [True, False], ids=['an episode', 'a file'])
def test_build_counts_a_file_that_does_not_read_in_full_as_unreadable_not_as_a_copy(
    client: TestClient, db: Path, tmp_path: Path, stored: bool
) -> None:
    """t1 has one copy that reads, an episode's or a file's, and a file that doesn't."""
    _record(db, [_trace('t2', 'b')])
    if stored:
        _record(db, [_trace('t1')])
    else:
        write_trace(_trace('t1'), tmp_path / 'traces' / 'whole.jsonl')
    _write_with_bad_step(_trace('t1'), tmp_path / 'traces' / 'cut.jsonl')

    built = client.post('/api/datasets/build', json=BUILD).json()

    assert (built['counts']['kept'], built['unreadable_files']) == (2, 1)
    assert built['counts']['unread'] == {
        'episode_without_trace': 0,
        'merged_copy': 0,
        'conflicting_copy': 0,
        'unreadable_trace': 1,
    }


def test_build_counts_each_file_of_a_trace_once_when_none_reads_in_full(
    client: TestClient, db: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _record(db, [_trace('t2', 'b')])
    for name in ('a', 'b'):
        _write_with_bad_step(_trace('t1'), tmp_path / 'traces' / f'{name}.jsonl')

    built = client.post('/api/datasets/build', json=BUILD).json()

    assert (built['counts']['kept'], built['unreadable_files']) == (1, 2)
    assert built['counts']['unread']['unreadable_trace'] == 2
    logged = [record.getMessage() for record in caplog.records]
    assert len([line for line in logged if 'could not be read in full' in line]) == 2


def test_build_counts_two_files_of_a_trace_that_agree_as_one_merged_copy(
    client: TestClient, tmp_path: Path
) -> None:
    for name in ('a', 'b'):
        write_trace(_trace('t1'), tmp_path / 'traces' / f'{name}.jsonl')

    built = client.post('/api/datasets/build', json=BUILD).json()

    assert (built['counts']['kept'], built['counts']['unread']['merged_copy']) == (1, 1)


def test_build_reports_trace_files_that_all_fail_to_read(
    client: TestClient, tmp_path: Path
) -> None:
    (tmp_path / 'traces').mkdir()
    no_summary = json.dumps({'event': 'start', 'trace_id': 'x'}) + '\n'
    (tmp_path / 'traces' / 'broken.jsonl').write_text(no_summary)

    response = client.post('/api/datasets/build', json=BUILD)

    assert (response.status_code, response.json()['detail']) == (
        409,
        'The console holds no traces that read as one (1 left out)',
    )
