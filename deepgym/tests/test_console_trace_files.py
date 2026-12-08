"""Tests for the console's trace file routes, on traces dg.trace really wrote."""

import base64
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym import DeepGym
from deepgym.models import Action, MultiTurnEnvironment
from deepgym.session import LocalBackend, Session
from deepgym.traces import AgentMeta, EnvFingerprint, Provenance, TracedSession, TraceMessage
from deepgym.traces.capture import UNFINISHED
from tests.console_client import make_client
from tests.trace_samples import png

PNG = png()

FINAL_VERIFIER = (
    'import json, pathlib\n'
    'ok = pathlib.Path("out.txt").exists() and pathlib.Path("out.txt").read_text() == "hi"\n'
    'print(json.dumps({"score": float(ok), "passed": ok, "details": "checked out.txt"}))\n'
)
ENV = MultiTurnEnvironment(
    name='write_out', task='Write hi to out.txt', final_verifier_code=FINAL_VERIFIER, max_steps=4
)
AGENT = AgentMeta(name='scripted', version='1', model='test-model')
WRITE = Action(action_type='write_file', path='out.txt', content='hi')
UNGRADED = 'provider_error'


class _Desktop(LocalBackend):
    """A local backend with a 'desktop' that shows PNG after every action."""

    def start_desktop(self) -> None:
        """Pretend a desktop started."""

    def screenshot(self) -> str:
        """Return the same PNG each time."""
        return base64.b64encode(PNG).decode()


@pytest.fixture()
def trace_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Where dg.trace writes and the console reads."""
    directory = tmp_path / 'traces'
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(directory))
    return directory


@pytest.fixture()
def client(tmp_path: Path, trace_dir: Path) -> TestClient:
    return make_client(tmp_path, trace_dir=trace_dir)


def _desktop_trace(trace_dir: Path) -> TracedSession:
    """An unstarted desktop episode of ENV, recorded into *trace_dir* as dg.trace names it."""
    env = ENV.model_copy(update={'desktop': True})
    provenance = Provenance(
        env=EnvFingerprint.of(env),
        agent=AGENT,
        provider='local',
        deepgym_version='test',
        started_at=datetime.now(timezone.utc),
    )
    session = TracedSession(Session(env, _Desktop()), env, provenance)
    session.path = trace_dir / f'{session.trace_id}.jsonl'
    return session


def _episode(
    command: str | None, *, env: MultiTurnEnvironment = ENV, agent: AgentMeta = AGENT
) -> str:
    """Trace one local episode: run *command* and score it, or abandon it unscored (None)."""
    with DeepGym(mode='local').trace(env, agent) as tr:
        tr.start()
        if command is None:
            tr.abandon('provider_error', 'model unreachable')
        else:
            tr.step(Action(action_type='bash', content=command))
        tr.score()
    return tr.trace_id


def _ids(client: TestClient, query: str = '') -> list[str]:
    return [row['id'] for row in client.get(f'/api/trace-files{query}').json()['traces']]


class TestList:
    """GET /api/trace-files lists the index's traces newest first, a page at a time."""

    def test_pages_newest_first_with_the_total(self, client: TestClient) -> None:
        oldest, middle, newest = (_episode(f'printf {n} > out.txt') for n in 'abc')

        first = client.get('/api/trace-files?limit=2').json()
        rest = client.get('/api/trace-files?offset=2&limit=2').json()

        assert [row['id'] for row in first['traces']] == [newest, middle]
        assert [row['id'] for row in rest['traces']] == [oldest]
        assert first['total'] == rest['total'] == 3
        assert _ids(client) == [newest, middle, oldest]  # no limit: every trace

    def test_rows_carry_the_verdict_honestly(self, client: TestClient) -> None:
        passed = _episode('printf hi > out.txt')
        failed = _episode('printf no > out.txt')
        unjudged = _episode(None)

        rows = {row['id']: row for row in client.get('/api/trace-files').json()['traces']}

        assert rows[passed] == {
            **rows[passed],
            'verdict': 'pass',
            'has_verdict': True,
            'score': 1.0,
            'passed': True,
            'status': 'complete',
            'environment': 'write_out',
            'agent': 'scripted',
            'model': 'test-model',
            'provider': 'local',
            'steps': 1,
        }
        assert rows[passed]['duration_ms'] > 0
        assert (rows[failed]['verdict'], rows[failed]['score']) == ('fail', 0.0)
        # A provider that failed judged nothing: no score, never a failed 0.
        assert rows[unjudged] == {
            **rows[unjudged],
            'verdict': 'no_verdict',
            'has_verdict': False,
            'score': None,
            'passed': None,
            'error_type': 'provider_error',
        }

    def test_filters_and_facets(self, client: TestClient) -> None:
        other_env = ENV.model_copy(update={'name': 'other_env'})
        other_agent = AgentMeta(name='react', model='other-model')
        passed = _episode('printf hi > out.txt')
        unjudged = _episode(None, env=other_env)
        react = _episode('printf no > out.txt', agent=other_agent)

        page = client.get('/api/trace-files?verdict=pass').json()

        assert ([row['id'] for row in page['traces']], page['total']) == ([passed], 1)
        assert page['facets'] == {
            'environments': ['other_env', 'write_out'],
            'agents': ['react', 'scripted'],
            'models': ['other-model', 'test-model'],
            'verdicts': {'pass': 1, 'fail': 1, 'no_verdict': 1},
        }
        assert _ids(client, '?verdict=pass&verdict=no_verdict') == [unjudged, passed]
        assert _ids(client, '?environment=other_env') == [unjudged]
        assert _ids(client, '?agent=react') == _ids(client, '?model=other-model') == [react]
        assert _ids(client, '?status=complete&environment=write_out') == [react, passed]
        assert client.get('/api/trace-files?verdict=maybe').status_code == 422

    def test_a_trace_in_progress_is_listed_unscored(self, client: TestClient) -> None:
        tr = DeepGym(mode='local').trace(ENV, AGENT)
        try:
            tr.start()
            tr.step(Action(action_type='bash', content='printf hi > out.txt'))

            (row,) = client.get('/api/trace-files?status=incomplete').json()['traces']
        finally:
            tr.close()

        assert row == {
            **row,
            'id': tr.trace_id,
            'status': 'incomplete',
            'verdict': 'no_verdict',
            'score': None,
            'error_type': None,
            'duration_ms': None,
            'finished_at': None,
            'error': UNFINISHED,
        }

    def test_unreadable_trace_files_are_counted_not_fatal(
        self, client: TestClient, trace_dir: Path
    ) -> None:
        kept = _episode('printf hi > out.txt')
        (trace_dir / 'broken.jsonl').write_text('{"event": "start"}\n', encoding='utf-8')
        (trace_dir / 'export.jsonl').write_text('{"not": "a trace"}\n', encoding='utf-8')

        page = client.get('/api/trace-files').json()

        assert ([row['id'] for row in page['traces']], page['unreadable']) == ([kept], 1)

    def test_empty_directory(self, client: TestClient) -> None:
        page = client.get('/api/trace-files').json()

        assert page == {
            'traces': [],
            'total': 0,
            'facets': {
                'environments': [],
                'agents': [],
                'models': [],
                'verdicts': {'pass': 0, 'fail': 0, 'no_verdict': 0},
            },
            'unreadable': 0,
        }


class TestDetail:
    """GET /api/trace-files/{id} returns the whole trace; screenshots are served apart."""

    def test_detail_is_the_whole_trace_with_screenshot_urls(
        self, client: TestClient, trace_dir: Path
    ) -> None:
        with _desktop_trace(trace_dir) as tr:
            tr.start()
            tr.step(WRITE, [TraceMessage(role='assistant', content='writing out.txt')])
            tr.score()

        response = client.get(f'/api/trace-files/{tr.trace_id}')

        assert response.status_code == 200
        body = response.json()
        trace = body['trace']
        base = f'/api/trace-files/{tr.trace_id}/steps'
        assert (body['id'], body['verdict'], body['score']) == (tr.trace_id, 'pass', 1.0)
        assert (trace['trace_id'], trace['status'], trace['turns']) == (
            tr.trace_id,
            'complete',
            [[1]],
        )
        assert trace['initial_observation']['screenshot'] == f'{base}/0/screenshot'
        (step,) = trace['steps']
        assert step['observation']['screenshot'] == f'{base}/1/screenshot'
        assert step['action'] == {**step['action'], 'action_type': 'write_file', 'path': 'out.txt'}
        assert step['messages'] == [
            {
                'role': 'assistant',
                'content': 'writing out.txt',
                'token_ids': None,
                'logprobs': None,
                'weight_version': None,
            }
        ]
        assert (trace['result']['passed'], trace['provenance']['agent']['model']) == (
            True,
            'test-model',
        )

    def test_screenshots_are_served_as_png(self, client: TestClient, trace_dir: Path) -> None:
        with _desktop_trace(trace_dir) as tr:
            tr.start()
            tr.step(WRITE)
        base = f'/api/trace-files/{tr.trace_id}/steps'

        initial = client.get(f'{base}/0/screenshot')
        first = client.get(f'{base}/1/screenshot')

        assert (initial.status_code, initial.headers['content-type']) == (200, 'image/png')
        assert initial.content == first.content == PNG
        assert client.get(f'{base}/2/screenshot').status_code == 404
        assert client.get(f'{base}/-1/screenshot').status_code == 422

    @pytest.mark.parametrize('route', ['trace-files', 'traces'])
    def test_a_screenshot_that_is_not_ascii_is_refused(
        self, client: TestClient, trace_dir: Path, monkeypatch: pytest.MonkeyPatch, route: str
    ) -> None:
        monkeypatch.setattr(_Desktop, 'screenshot', lambda self: 'aGVsbG8=é')
        with _desktop_trace(trace_dir) as tr:
            tr.start()
            tr.step(WRITE)

        refused = client.get(f'/api/{route}/{tr.trace_id}/steps/0/screenshot')

        assert refused.status_code == 422
        assert refused.json()['detail'].startswith('The screenshot is not valid base64')

    def test_a_shell_trace_has_no_screenshots(self, client: TestClient) -> None:
        trace_id = _episode('printf hi > out.txt')

        trace = client.get(f'/api/trace-files/{trace_id}').json()['trace']

        assert trace['initial_observation']['screenshot'] is None
        assert (trace['steps'][0]['observation']['content'], trace['steps'][0]['exit_code']) == (
            '',
            0,
        )
        assert client.get(f'/api/trace-files/{trace_id}/steps/1/screenshot').status_code == 404

    def test_a_trace_without_a_verdict_is_unscored(self, client: TestClient) -> None:
        trace_id = _episode(None)

        body = client.get(f'/api/trace-files/{trace_id}').json()

        assert (body['verdict'], body['score'], body['error_type']) == (
            'no_verdict',
            None,
            'provider_error',
        )
        assert body['trace']['result']['output'] == 'Not graded: model unreachable'

    @pytest.mark.parametrize(
        ('abandon', 'grade'),
        [
            (False, {'has_verdict': True, 'score': 1.0, 'passed': True, 'error_type': None}),
            # Without a verdict an earlier grade has no score either, never a failed 0.
            (True, {'has_verdict': False, 'score': None, 'passed': None, 'error_type': UNGRADED}),
        ],
    )
    def test_every_earlier_grade_is_shown_with_its_verdict(
        self, client: TestClient, abandon: bool, grade: dict
    ) -> None:
        with DeepGym(mode='local').trace(ENV, AGENT) as tr:
            tr.start()
            if abandon:
                tr.abandon('provider_error', 'model unreachable')
            else:
                tr.step(Action(action_type='bash', content='printf hi > out.txt'))
            tr.score()
            tr.score()

        body = client.get(f'/api/trace-files/{tr.trace_id}').json()

        assert body['prior_grades'] == [grade]
        assert len(body['trace']['prior_results']) == 1
        assert {key: body[key] for key in grade} == grade

    def test_a_trace_in_progress_is_served_unscored(self, client: TestClient) -> None:
        tr = DeepGym(mode='local').trace(ENV, AGENT)
        try:
            tr.start()
            tr.step(Action(action_type='bash', content='printf hi > out.txt'))

            body = client.get(f'/api/trace-files/{tr.trace_id}').json()
        finally:
            tr.close()

        trace = body['trace']
        assert (body['status'], body['finished_at'], body['duration_ms']) == (
            'incomplete',
            None,
            None,
        )
        assert (trace['result'], trace['error'], len(trace['steps'])) == (None, UNFINISHED, 1)

    def test_a_record_cut_short_by_a_crash_is_dropped(self, client: TestClient) -> None:
        tr = DeepGym(mode='local').trace(ENV, AGENT)
        with tr:
            tr.start()
            tr.step(Action(action_type='bash', content='printf hi > out.txt'))
        with tr.path.open('a', encoding='utf-8') as file:
            file.write('{"event": "step", "step": {"ind')

        trace = client.get(f'/api/trace-files/{tr.trace_id}').json()['trace']

        assert (trace['status'], len(trace['steps'])) == ('incomplete', 1)

    def test_a_trace_whose_steps_are_corrupt_is_reported(self, client: TestClient) -> None:
        tr = DeepGym(mode='local').trace(ENV, AGENT)
        with tr:
            tr.start()
        with tr.path.open('a', encoding='utf-8') as file:
            file.write('{"event": "step", "step": {"index": "x"}}\n')

        response = client.get(f'/api/trace-files/{tr.trace_id}')

        assert response.status_code == 422
        assert f'Trace {tr.trace_id} could not be read' in response.json()['detail']

    def test_unknown_trace_is_404(self, client: TestClient) -> None:
        assert client.get('/api/trace-files/nothere').status_code == 404
        assert client.get('/api/trace-files/nothere/steps/0/screenshot').status_code == 404

    @pytest.mark.parametrize('trace_id', ['..', '...secret', 'a.b', 'x' * 65, '%2E%2E%2Fsecret'])
    def test_ids_outside_the_schema_pattern_are_refused(
        self, client: TestClient, trace_id: str
    ) -> None:
        assert client.get(f'/api/trace-files/{trace_id}').status_code in (404, 422)

    def test_files_outside_the_traces_directory_are_never_served(
        self, client: TestClient, trace_dir: Path, tmp_path: Path
    ) -> None:
        trace_id = _episode('printf hi > out.txt')
        outside = tmp_path / f'{trace_id}.jsonl'
        (trace_dir / f'{trace_id}.jsonl').rename(outside)
        (trace_dir / 'linked.jsonl').symlink_to(outside)

        assert client.get(f'/api/trace-files/{trace_id}').status_code == 404

    def test_trace_routes_need_the_token(self, tmp_path: Path, trace_dir: Path) -> None:
        trace_id = _episode('printf hi > out.txt')
        client = make_client(tmp_path, trace_dir=trace_dir)
        client.headers.pop('X-DeepGym-Token')

        assert client.get('/api/trace-files').status_code == 403
        assert client.get(f'/api/trace-files/{trace_id}').status_code == 403
        assert client.get(f'/api/trace-files/{trace_id}/steps/0/screenshot').status_code == 403
