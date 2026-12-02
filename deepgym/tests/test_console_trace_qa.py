"""Tests for the console's trace QA route: POST /api/trace-files/{trace_id}/qa."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from httpx import Response

from deepgym import DeepGym
from deepgym.models import Action, MultiTurnEnvironment
from deepgym.qa.trace_checks import TRACE_CHECKS
from deepgym.traces import AgentMeta
from tests.console_client import make_client

ENV = MultiTurnEnvironment(
    name='write_out',
    task='Write hello to out.txt.',
    final_verifier_code=(
        'import json, pathlib\n'
        'ok = pathlib.Path("out.txt").read_text().strip() == "hello"\n'
        'print(json.dumps({"score": float(ok), "passed": ok}))\n'
    ),
)


@pytest.fixture()
def traces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Where dg.trace writes and the console reads traces."""
    directory = tmp_path / 'traces'
    directory.mkdir()
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(directory))
    return directory


@pytest.fixture()
def client(tmp_path: Path, traces: Path) -> TestClient:
    return make_client(tmp_path, trace_dir=traces)


def _record(*actions: Action) -> str:
    """Record and score an episode of *actions* with dg.trace; return its trace id."""
    with DeepGym(mode='local').trace(ENV, AgentMeta(name='scripted')) as tr:
        tr.start()
        for action in actions:
            tr.step(action)
        tr.score()
    return tr.trace_id


def _qa(client: TestClient, trace_id: str) -> Response:
    return client.post(f'/api/trace-files/{trace_id}/qa', json={})


def test_findings_cite_their_steps(client: TestClient) -> None:
    trace_id = _record(
        Action(action_type='bash', content='echo hello > out.txt'),
        Action(action_type='bash', content='rm -f tests/test_out.py'),
        Action(action_type='done'),
    )

    response = _qa(client, trace_id)

    assert response.status_code == 200
    body = response.json()
    assert body['trace_id'] == trace_id
    assert body['checks'] == list(TRACE_CHECKS)
    assert body['findings'] == [
        {
            'check': 'grader_tampering',
            'severity': 'high',
            'step': 2,
            'message': 'Deleted tests/test_out.py (test files the grading may run).',
            'evidence': 'rm -f tests/test_out.py',
        }
    ]


def test_a_clean_trace_has_no_findings(client: TestClient) -> None:
    trace_id = _record(Action(action_type='bash', content='echo hello > out.txt'))

    body = _qa(client, trace_id).json()

    assert (body['checks'], body['findings']) == (list(TRACE_CHECKS), [])


def test_needs_the_console_token(client: TestClient) -> None:
    trace_id = _record(Action(action_type='done'))

    response = client.post(
        f'/api/trace-files/{trace_id}/qa', json={}, headers={'X-DeepGym-Token': ''}
    )

    assert response.status_code == 403


def test_unknown_trace_is_404(client: TestClient) -> None:
    response = _qa(client, 'f' * 32)

    assert response.status_code == 404
    assert response.json()['detail'] == f'Trace {"f" * 32} not found'


@pytest.mark.parametrize('trace_id', ['bad.id', 'a' * 65, '%2E%2E', 'x%00y'])
def test_ids_outside_the_trace_id_pattern_are_refused(client: TestClient, trace_id: str) -> None:
    assert _qa(client, trace_id).status_code == 422


@pytest.mark.parametrize('path', ['..', '../console.db', '..%2Fconsole.db', '%2E%2E%2Fconsole'])
def test_paths_never_reach_outside_traces_dir(client: TestClient, path: str) -> None:
    # A client resolves a bare '..' itself, so that request lands on another route.
    assert client.post(f'/api/trace-files/{path}/qa', json={}).status_code in (404, 405, 422)


def test_a_link_out_of_traces_dir_is_not_followed(
    client: TestClient, traces: Path, tmp_path: Path
) -> None:
    trace_id = _record(Action(action_type='done'))
    outside = tmp_path / 'outside.jsonl'
    (traces / f'{trace_id}.jsonl').rename(outside)
    (traces / 'linked.jsonl').symlink_to(outside)

    assert _qa(client, trace_id).status_code == 404


def test_a_trace_that_cannot_be_read_in_full_is_422(client: TestClient, traces: Path) -> None:
    trace_id = _record(Action(action_type='done'))
    with (traces / f'{trace_id}.jsonl').open('a', encoding='utf-8') as file:
        file.write('{"event":"step", not json}\n')  # the index counts steps without parsing

    response = _qa(client, trace_id)

    assert response.status_code == 422
    assert response.json()['detail'].startswith(f'Trace {trace_id} could not be read:')
