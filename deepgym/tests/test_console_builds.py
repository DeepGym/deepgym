"""The /api/builds routes that read: the list of builds, and one build."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym.console.app import create_app
from deepgym.factory.build_record import BUILD_STATUSES
from deepgym.factory.build_store import BuildLog, build_file
from deepgym.factory.builder_gate import GateNotRunError
from deepgym.redaction import redactor
from tests.build_records import AGENT_CRASH, HALF_EMOJI, a_build, a_record, a_report, a_workspace
from tests.console_client import TOKEN, make_client

_STARTED = datetime(2026, 12, 3, 9, 0, tzinfo=timezone.utc)


def _counts(**seen: int) -> dict[str, int]:
    return dict.fromkeys(BUILD_STATUSES, 0) | seen


def test_list_is_newest_first_with_a_count_per_status(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    assert client.get('/api/builds').json() == {'builds': [], 'total': 0, 'counts': _counts()}
    passed = a_build(a_report('pass'), started_at=_STARTED, gym='ledger')
    crashed = a_build(AGENT_CRASH, started_at=_STARTED + timedelta(hours=1), agent='codex')
    later = a_record(started_at=_STARTED + timedelta(hours=2), headless=False)
    running = BuildLog.start(later, redactor(()))
    counts = _counts(gate_passed=1, agent_crashed=1, running=1)

    page = client.get('/api/builds').json()
    crashes = client.get('/api/builds', params={'status': 'agent_crashed'}).json()
    failures = client.get('/api/builds', params={'status': 'gate_failed'}).json()
    second = client.get('/api/builds', params={'offset': 1, 'limit': 1}).json()

    assert [build['id'] for build in page['builds']] == [running.record.id, crashed.id, passed.id]
    assert (page['total'], page['counts']) == (3, counts)
    assert page['builds'][2] == {
        'id': passed.id,
        'source': '/src/repo',
        'agent': 'claude',
        'headless': True,
        'status': 'gate_passed',
        'gym': 'ledger',
        'started_at': '2026-12-03T09:00:00Z',
        'finished_at': passed.finished_at.isoformat().replace('+00:00', 'Z'),
    }
    assert [build['id'] for build in crashes['builds']] == [crashed.id]
    assert (crashes['total'], crashes['counts']) == (1, counts)
    assert failures == {'builds': [], 'total': 0, 'counts': counts}
    assert ([build['id'] for build in second['builds']], second['total']) == ([crashed.id], 3)


def test_a_repair_has_the_name_of_its_gym_from_the_start(tmp_path: Path) -> None:
    for source, repair in (('/envs/ledger', True), ('/src/repo', False)):
        BuildLog.start(a_record(source=source, repair=repair), redactor(()))
    page = make_client(tmp_path).get('/api/builds').json()
    assert {build['source']: build['gym'] for build in page['builds']} == {
        '/envs/ledger': 'ledger',
        '/src/repo': None,
    }


@pytest.mark.parametrize(
    'query',
    ['status=finished', 'offset=-1', 'limit=0', 'limit=many', 'stauts=running', 'limit=1&limit=2'],
)
def test_list_refuses_a_filter_or_a_page_it_does_not_know(tmp_path: Path, query: str) -> None:
    assert make_client(tmp_path).get(f'/api/builds?{query}').status_code == 422


def test_a_build_takes_no_query_parameters(tmp_path: Path) -> None:
    build = a_build(a_report('pass'), workspace=str(a_workspace(tmp_path)))
    client = make_client(tmp_path)

    refused = [
        client.get(f'/api/builds/{build.id}?after=3'),
        client.get(f'/api/builds/{build.id}/files/SOURCE.md?raw=1'),
        client.post(f'/api/builds/{build.id}/rerun?headless=false', json={}),
    ]

    assert [response.status_code for response in refused] == [422, 422, 422]
    assert client.get('/api/builds').json()['total'] == 1  # Nothing was started.


def test_a_running_build_whose_process_is_gone_reads_as_interrupted(
    tmp_path: Path, builds_dir: Path
) -> None:
    client = make_client(tmp_path)
    log = BuildLog.start(a_record(), redactor(()))
    path = f'/api/builds/{log.record.id}'
    alive = client.get(path).json()

    build_file(builds_dir, log.record.id, '.lock').unlink()  # Nobody holds it any more.
    gone = client.get(path).json()
    listed = client.get('/api/builds', params={'status': 'interrupted'}).json()

    assert (alive['status'], gone['status']) == ('running', 'interrupted')
    assert (gone['finished_at'], gone['exit_code'], gone['gate']) == (None, None, None)
    assert [build['id'] for build in listed['builds']] == [log.record.id]
    assert listed['counts'] == _counts(interrupted=1)


def test_a_build_shows_its_session_its_files_and_its_gate_report(tmp_path: Path) -> None:
    workspace = a_workspace(tmp_path)
    delivered = tmp_path / 'deepgym-build-1-gym-ab12cd34' / 'envs' / 'ledger'
    report = a_report('pass', 'empty_fails', 'controls', 'mutants_killed', score=1.0)
    events = [{'type': 'message', 'text': 'Reading the source'}, {'stdout': 'not JSON'}]
    build = a_build(
        report,
        *events,
        source=str(tmp_path / 'my repo'),
        mode='local',
        unsafe_local_qa=True,
        workspace=str(workspace),
        gym='ledger',
        gym_path=str(delivered),
        trace_id='f' * 32,
    )

    detail = make_client(tmp_path).get(f'/api/builds/{build.id}').json()

    command = f"deepgym build '{tmp_path}/my repo' --agent claude --headless --mode local"
    assert detail['command'] == f'{command} --unsafe-local-qa'
    assert (detail['status'], detail['exit_code'], detail['error']) == ('gate_passed', 0, None)
    assert (detail['workspace'], detail['gym']) == (str(workspace), 'ledger')
    assert (detail['gym_path'], detail['environment']) == (str(delivered), None)
    assert detail['session'] == {'trace_id': 'f' * 32, 'events': events}
    assert detail['files'] == [
        {'path': 'SOURCE.md', 'bytes': 25},
        {'path': 'envs/ledger/CLAUDE.md', 'bytes': 32},
        {'path': 'envs/ledger/data.bin', 'bytes': 3},
        {'path': 'envs/ledger/task.md', 'bytes': 21},
        {'path': 'qa/ledger.json', 'bytes': 2},
    ]
    # The checks as GET /api/qa sends them, scores and all: the page groups them itself.
    assert detail['gate'] == {
        'status': 'pass',
        'checks': json.loads(report.model_dump_json())['checks'],
        'mode': 'local',
        'checked_at': report.created_at.isoformat().replace('+00:00', 'Z'),
        'environment_sha256': None,
    }


def test_a_build_with_no_session_no_gym_and_no_gate_says_so_with_nulls(tmp_path: Path) -> None:
    gone = tmp_path / 'deleted-gym' / 'envs' / 'ledger'
    crashed = a_build(AGENT_CRASH, headless=False, workspace=str(tmp_path / 'deleted'))
    refused = a_build(ValueError('Stale builder control'), gym='ledger', gym_path=str(gone))
    unchecked = a_build(GateNotRunError("No module named 'modal'"), gym='ledger')
    undecided = a_build(a_report('inconclusive'), gym='ledger')
    client = make_client(tmp_path)

    crash = client.get(f'/api/builds/{crashed.id}').json()
    refusal = client.get(f'/api/builds/{refused.id}').json()
    not_run = client.get(f'/api/builds/{unchecked.id}').json()
    gate = client.get(f'/api/builds/{undecided.id}').json()['gate']

    assert (crash['status'], crash['exit_code']) == ('agent_crashed', 2)
    assert (crash['error'], crash['session'], crash['gate']) == (str(AGENT_CRASH), None, None)
    assert crash['files'] == []
    assert (crash['gym'], crash['gym_path'], crash['environment']) == (None, None, None)
    assert crash['command'] == 'deepgym build /src/repo --agent claude --mode docker'
    assert (refusal['status'], refusal['error']) == ('gate_failed', 'Stale builder control')
    assert (refusal['gym_path'], refusal['environment']) == (str(gone), None)
    assert refusal['session'] == {'trace_id': None, 'events': []}
    assert (not_run['status'], not_run['exit_code'], not_run['gate']) == ('gate_not_run', 2, None)
    assert not_run['error'] == "No module named 'modal'"
    assert gate['status'] == 'inconclusive'
    assert [check['name'] for check in gate['checks']] == ['reference_passes']


def test_half_an_emoji_in_a_build_is_served(tmp_path: Path) -> None:
    event = {'type': 'message', 'text': f'cut here {HALF_EMOJI}'}
    build = a_build(ValueError(f'said {HALF_EMOJI}'), event)

    response = make_client(tmp_path).get(f'/api/builds/{build.id}')

    assert response.status_code == 200 and response.content.isascii()
    assert response.json()['session']['events'] == [event]
    assert response.json()['error'] == f'said {HALF_EMOJI}'


def test_a_session_line_json_cannot_carry_is_served_as_text(
    tmp_path: Path, builds_dir: Path
) -> None:
    lines = ['{"cost": NaN}', '{"a":' * 300 + '1' + '}' * 300, '{"type": "message"}']
    build = a_build(a_report('pass'))
    # As a build of another version, or anything else that writes the file, could leave it.
    build_file(builds_dir, build.id, '.jsonl').write_text(''.join(f'{line}\n' for line in lines))

    response = make_client(tmp_path).get(f'/api/builds/{build.id}')

    assert response.status_code == 200
    assert response.json()['session']['events'] == [
        {'stdout': lines[0]},
        {'stdout': lines[1]},
        {'type': 'message'},
    ]


@pytest.mark.parametrize('build_id', ['0' * 32, 'nope', 'A' * 32, '%2e%2e'])
def test_an_unknown_build_is_not_found(tmp_path: Path, build_id: str) -> None:
    client = make_client(tmp_path)

    responses = [
        client.get(f'/api/builds/{build_id}'),
        client.get(f'/api/builds/{build_id}/files/SOURCE.md'),
        client.post(f'/api/builds/{build_id}/rerun', json={}),
    ]

    assert [response.status_code for response in responses] == [404, 404, 404]
    assert not (tmp_path / 'builds').exists()


def test_builds_need_the_launch_token_and_writes_need_json(tmp_path: Path) -> None:
    build = a_build(a_report('pass'))
    anyone = TestClient(create_app(tmp_path / 'c.db', tmp_path / 'qa', token=TOKEN))
    client = make_client(tmp_path)
    rerun = f'/api/builds/{build.id}/rerun'

    refused = [
        anyone.get('/api/builds'),
        anyone.get(f'/api/builds/{build.id}'),
        anyone.get(f'/api/builds/{build.id}/files/SOURCE.md'),
        anyone.post(rerun, json={}),
        client.post(rerun, json={}, headers={'Origin': 'https://evil.example'}),
        client.post(rerun, content=b'{}', headers={'Content-Type': 'text/plain'}),
    ]

    assert [response.status_code for response in refused] == [403, 403, 403, 403, 403, 415]
