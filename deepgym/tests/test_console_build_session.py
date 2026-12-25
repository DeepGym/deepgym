"""The session a headless build records is never graded: it opens from the build's page, and no
list, count or rate of the UI holds it."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym.console import record_episode
from deepgym.traces import Trace
from tests.build_records import a_build, a_report
from tests.console_client import make_client
from tests.trace_samples import graded_trace, unjudged_trace

SESSION = graded_trace().model_copy(update={'result': None})

pytestmark = pytest.mark.usefixtures('builds_dir')


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    return make_client(tmp_path)


def _recorded(tmp_path: Path, trace: Trace) -> str:
    """Store *trace* as a build stores its session, in the console's database; return its page."""
    record_episode(trace, db_path=tmp_path / 'console.db')
    return f'/api/traces/{trace.trace_id}'


def test_the_session_of_a_build_opens_with_its_steps_and_checks(
    client: TestClient, tmp_path: Path
) -> None:
    page = _recorded(tmp_path, SESSION)
    before = client.get(page).status_code

    a_build(a_report('pass'), trace_id=SESSION.trace_id)
    a_build(a_report('fail'), trace_id='a-later-builds-session')

    opened = client.get(page).json()
    assert before == 404
    assert opened['trace']['trace_id'] == SESSION.trace_id
    assert len(opened['trace']['steps']) == len(SESSION.steps)
    assert client.get(f'{page}/steps/0/screenshot').status_code == 200
    assert client.post(f'{page}/qa', json={}).json()['trace_id'] == SESSION.trace_id


def test_no_list_count_or_rate_holds_the_session_of_a_build(
    client: TestClient, tmp_path: Path
) -> None:
    build = a_build(a_report('pass'), trace_id=SESSION.trace_id)
    paths = {
        path
        for path, methods in client.app.openapi()['paths'].items()
        if 'get' in methods and '{' not in path and path != '/api/sandboxes'
    } | {f'/api/builds/{build.id}'}

    before = {path: client.get(path).json() for path in paths}
    page = _recorded(tmp_path, SESSION)

    assert client.get(page).status_code == 200
    assert {path: client.get(path).json() for path in paths} == before
    assert {'/api/traces', '/api/episodes', '/api/environments', '/api/unregistered'} <= paths


@pytest.mark.parametrize('trace', [SESSION, unjudged_trace()], ids=['not graded', 'no verdict'])
def test_a_trace_without_a_verdict_that_is_no_builds_session_stays_closed(
    client: TestClient, tmp_path: Path, trace: Trace
) -> None:
    a_build(a_report('pass'), trace_id='another-session')
    a_build(a_report('pass'))

    assert client.get(_recorded(tmp_path, trace)).status_code == 404


def test_a_run_that_was_graded_without_a_verdict_stays_closed_whoever_names_it(
    client: TestClient, tmp_path: Path
) -> None:
    trace = unjudged_trace()
    a_build(a_report('pass'), trace_id=trace.trace_id)

    assert client.get(_recorded(tmp_path, trace)).status_code == 404
