"""Tests for the console API: environments, runs, sandboxes and QA reports."""

import json
import os
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym import DeepGym, registry
from deepgym.console.db import connect
from deepgym.console.environments import summarize
from deepgym.console.run_store import RunStore
from deepgym.console.schemas import RunSpec, RunSummary
from deepgym.harbor import register_tasks
from deepgym.models import RunResult
from deepgym.qa.report import QACheck, QAReport, write_report
from deepgym.sandboxes.apple import AppleContainer
from deepgym.sandboxes.docker import DockerContainer
from deepgym.traces import AgentMeta, load_trace
from tests.console_client import make_client

REVERSE_WRONG = 'def reverse_string(s: str) -> str:\n    return s\n'
AGENT = AgentMeta(name='scripted')
# A task whose image is built from its environment/ folder, which its hash reads.
BUILT_TASK = Path(__file__).resolve().parent / 'fixtures' / 'harbor' / 'tasks' / 'hello-built'
# The EnvFingerprint fields an environment's detail gives for its files as they are now.
HASHES = {
    'environment_sha256',
    'task_sha256',
    'verifier_sha256',
    'step_verifier_sha256',
    'reference_sha256',
}


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    """Console allowed to run custom solutions locally."""
    with make_client(tmp_path, allow_local_exec=True) as test_client:
        yield test_client


@pytest.fixture()
def multi_turn_env(tmp_path: Path, registry_cache: Path) -> str:
    """Register a multi-turn environment in the temp registry cache; return its id."""
    env_dir = tmp_path / 'fix_runs'
    _write_multi_turn_env(env_dir)
    registry.register_benchmark('mt', [env_dir], {'type': 'multi-turn', 'name': 'Fix runs'})
    return 'mt/fix_runs'


def _write_multi_turn_env(env_dir: Path) -> None:
    """Write a multi-turn environment the registry can load into the new folder *env_dir*."""
    env_dir.mkdir(parents=True)
    (env_dir / 'task.md').write_text('Fix runs.py.\n', encoding='utf-8')
    (env_dir / 'verifier.py').write_text('print(\'{"score": 1, "passed": true}\')\n')
    (env_dir / 'metadata.json').write_text(
        '{"type": "multi-turn", "max_steps": 5, "allowed_actions": ["bash", "done"]}'
    )
    (env_dir / 'reference_actions.json').write_text('[{"action_type": "done"}]')


def _wait_finished(client: TestClient, run_id: str, timeout_s: float = 60) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        run = client.get(f'/api/runs/{run_id}').json()
        if run['status'] in ('completed', 'failed'):
            return run
        time.sleep(0.2)
    raise AssertionError(f'run {run_id} did not finish in {timeout_s}s')


def _judged(db: Path, environment: str, count: int) -> list[RunSummary]:
    """Store *count* judged runs of *environment* as one eval; return them newest first."""
    store = RunStore(db)
    spec = RunSpec(environment=environment, solution='pass', reference=True, environment_sha256='h')
    runs = store.create_group([spec] * count, 'local', 'local')
    result = RunResult(score=1.0, passed=True, output='', stderr='', exit_code=0,
                       execution_time_ms=1.0, sandbox_id='local')  # fmt: skip
    for run in runs:
        store.complete(run.id, result, 1.0)
    return runs[::-1]


class TestEnvironments:
    @pytest.fixture(autouse=True)
    def library_ran(self, tmp_path: Path, registry_cache: Path) -> None:
        """A run of every gym the library ships, which lists them (tests/test_console_yours.py)."""
        for entry in registry.list_environments():
            _judged(tmp_path / 'console.db', registry.entry_label(entry), 1)

    def test_unmeasured_python_fixes_are_listed_and_filterable(self, client: TestClient) -> None:
        from deepgym.registry import load_suite

        names = {'inexact_range'}
        rows = client.get('/api/environments?difficulty=unmeasured').json()
        assert {row['id'] for row in rows if row['family'] == 'oss_python_fixes'} == {
            f'oss_python_fixes/{name}' for name in names
        }
        for name in names:
            detail = client.get(f'/api/environments/oss_python_fixes/{name}').json()
            assert detail['difficulty'] == 'unmeasured' and 'L4' in detail['tags']
        assert {env.name for env in load_suite('unmeasured')} >= names

    def test_list_has_every_kind(self, client: TestClient) -> None:
        entries = registry.list_environments()
        shipped = {summarize(e, []).kind for e in entries if not registry.is_example(e)}
        examples = {registry.entry_label(e) for e in entries if registry.is_example(e)}

        envs = client.get('/api/environments').json()

        # Every kind that ships outside the starter examples is listed, and no example is.
        assert shipped >= {'single-turn', 'computer-use'} and examples
        assert {env['kind'] for env in envs} >= shipped
        assert not examples & {env['id'] for env in envs}

    @pytest.mark.parametrize(
        ('query', 'field', 'value'),
        [('kind=computer-use', 'kind', 'computer-use'), ('difficulty=easy', 'difficulty', 'easy'),
         ('domain=browser', 'domain', 'browser')],
    )  # fmt: skip
    def test_filters(self, client: TestClient, query: str, field: str, value: str) -> None:
        envs = client.get(f'/api/environments?{query}').json()
        assert envs
        assert all(env[field] == value for env in envs)

    def test_detail_has_task_verifier_and_reference(self, client: TestClient) -> None:
        env = client.get('/api/environments/coin_change').json()
        assert env['name'] == 'Coin Change'
        assert env['kind'] == 'single-turn'
        assert 'coin' in env['task'].lower()
        assert 'def ' in env['verifier']
        assert env['reference']
        assert env['metadata']['id'] == 'env-012'

    def test_detail_of_nested_env(self, client: TestClient) -> None:
        response = client.get('/api/environments/cyber/web_path_traversal_toy')
        assert response.status_code == 200
        assert response.json()['domain'] == 'cyber'

    def test_computer_use_variant(self, client: TestClient) -> None:
        env = client.get('/api/environments/signup_form?variant=3').json()
        assert env['kind'] == 'computer-use'
        assert env['variants'] == 8
        assert env['variant'] == 3
        assert env['reference'] is None
        assert env['max_steps'] == 20
        assert {'click', 'type', 'done'} <= set(env['allowed_actions'])
        assert env['reference_actions'][-1]['action_type'] == 'done'

    def test_single_turn_detail_has_no_session(self, client: TestClient) -> None:
        env = client.get('/api/environments/coin_change').json()
        session = (env['reference_actions'], env['allowed_actions'], env['max_steps'])
        assert session == (None, [], None)

    def test_registered_multi_turn_env_is_listed_with_its_session(
        self, client: TestClient, multi_turn_env: str
    ) -> None:
        listed = client.get('/api/environments?kind=multi-turn').json()
        env = client.get(f'/api/environments/{multi_turn_env}').json()

        assert [(row['id'], row['name']) for row in listed] == [(multi_turn_env, 'Fix runs')]
        assert (env['kind'], env['max_steps'], env['allowed_actions']) == (
            'multi-turn',
            5,
            ['bash', 'done'],
        )
        assert [action['action_type'] for action in env['reference_actions']] == ['done']
        assert env['verifier'].startswith('print(')

    def test_unknown_env_is_404_with_a_short_error(self, client: TestClient) -> None:
        response = client.get('/api/environments/no_such_env_xyz')

        assert response.status_code == 404
        assert response.json() == {
            'detail': "Environment 'no_such_env_xyz' not found. "
            'Run deepgym list to see the registered names.'
        }

    def test_detail_hashes_are_those_a_trace_of_it_records(
        self, client: TestClient, multi_turn_env: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(client.app.state.trace_dir))
        env = registry.load_environment(multi_turn_env)
        with DeepGym(mode='local').trace(env, AGENT, variant=0) as tr:
            tr.start()
        recorded = load_trace(tr.path).provenance.env

        detail = client.get(f'/api/environments/{multi_turn_env}').json()

        assert {field: detail[field] for field in HASHES} == recorded.model_dump(include=HASHES)
        # It has no step verifier and no reference solution: null, as the trace has them.
        assert (detail['step_verifier_sha256'], detail['reference_sha256']) == (None, None)

    def test_detail_hashes_the_reference_solution_as_a_trace_given_it_does(
        self, client: TestClient
    ) -> None:
        env = registry.load_environment('coin_change')
        dg = DeepGym(mode='local')
        traced = dg.provenance(env, AGENT, reference=env.reference_solution).env

        detail = client.get('/api/environments/coin_change').json()

        assert {field: detail[field] for field in HASHES} == traced.model_dump(include=HASHES)
        assert detail['reference_sha256'] is not None
        assert detail['step_verifier_sha256'] is None  # single-turn: no step verifier

    def test_detail_hashes_differ_by_variant(self, client: TestClient) -> None:
        env = registry.load_environment('signup_form', variant=3)
        traced = DeepGym(mode='local').provenance(env, AGENT, variant=3).env

        first, fourth = (
            client.get(f'/api/environments/signup_form?variant={variant}').json()
            for variant in (0, 3)
        )

        # A variant fills the task's placeholders and the verifier's PARAMS.
        for field in ('environment_sha256', 'task_sha256', 'verifier_sha256'):
            assert first[field] != fourth[field], field
        assert {field: fourth[field] for field in HASHES} == traced.model_dump(include=HASHES)
        # Its reference is a scripted episode, not a solution, so it has no reference hash.
        assert (fourth['step_verifier_sha256'], fourth['reference_sha256']) == (None, None)

    @pytest.mark.skipif(os.geteuid() == 0, reason='root can read any file')
    @pytest.mark.usefixtures('registry_cache')
    def test_detail_of_an_env_that_cannot_be_hashed_has_no_hashes(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        task = shutil.copytree(BUILT_TASK, tmp_path / 'hello-built')
        register_tasks('fx', [task])
        dockerfile = task / 'environment' / 'Dockerfile'
        dockerfile.chmod(0o000)  # read by the hash of the definition, never to load it

        try:
            response = client.get('/api/environments/fx/hello-built')
        finally:
            dockerfile.chmod(0o644)

        assert response.status_code == 200
        detail = response.json()
        assert detail['task'] and detail['verifier']
        assert {field: detail[field] for field in HASHES} == dict.fromkeys(HASHES)


class TestRuns:
    def test_reference_run_passes(self, client: TestClient) -> None:
        response = client.post('/api/runs', json={'environments': ['reverse_string']})
        assert response.status_code == 202
        (queued,) = response.json()
        assert queued['reference'] is True

        run = _wait_finished(client, queued['id'])

        assert run['status'] == 'completed'
        assert run['passed'] is True
        assert run['score'] == 1.0
        assert run['provider'] == 'local'
        assert run['duration_ms'] > 0
        assert run['solution']
        assert len(run['result']['cases']) > 1

    def test_partly_wrong_solution_scores_zero_with_its_cases(self, client: TestClient) -> None:
        body = {'environments': ['reverse_string'], 'solution': REVERSE_WRONG, 'mode': 'local'}
        (queued,) = client.post('/api/runs', json=body).json()

        run = _wait_finished(client, queued['id'])

        assert run['status'] == 'completed'
        assert (run['passed'], run['score']) == (False, 0.0)  # built-ins are all or nothing
        assert run['reference'] is False
        assert {case['passed'] for case in run['result']['cases']} == {True, False}

    def test_a_solution_with_half_a_character_is_graded(self, client: TestClient) -> None:
        solution = 'def reverse_string(s):\n    return s[::-1]  # \ud83d'
        raw = json.dumps({'environments': ['reverse_string'], 'solution': solution})
        headers = {'Content-Type': 'application/json'}
        (queued,) = client.post('/api/runs', content=raw, headers=headers).json()

        run = _wait_finished(client, queued['id'])

        assert run['score'] == 1.0
        assert run['solution'] == solution.replace('\ud83d', '\N{REPLACEMENT CHARACTER}')

    def test_small_eval_shares_a_group(self, client: TestClient) -> None:
        # Gyms that are no starter examples: the API never lists an example's runs.
        body = {'environments': ['oss_python_fixes/empty_range', 'cyber/cve_2021_44228_log_triage']}
        queued = client.post('/api/runs', json=body).json()
        assert len({run['group_id'] for run in queued}) == 1

        for run in queued:
            _wait_finished(client, run['id'])
        listed = client.get(f'/api/runs?group_id={queued[0]["group_id"]}').json()['runs']

        assert sorted(run['environment'] for run in listed) == sorted(body['environments'])
        assert client.get('/api/runs?status=completed').json()['total'] == 2

    @pytest.mark.parametrize(
        ('body', 'code'),
        [({'environments': ['signup_form']}, 400), ({'environments': ['no_such_env']}, 404),
         ({'environments': []}, 422), ({'environments': ['fizzbuzz'], 'mode': 'nope'}, 422)],
    )  # fmt: skip
    def test_rejected_requests(self, client: TestClient, body: dict, code: int) -> None:
        assert client.post('/api/runs', json=body).status_code == code
        assert client.get('/api/runs').json() == {'runs': [], 'total': 0}

    def test_a_refused_body_that_holds_nan_gets_422(self, client: TestClient) -> None:
        raw = '{"environments": ["fizzbuzz"], "mode": NaN}'

        response = client.post(
            '/api/runs', content=raw, headers={'Content-Type': 'application/json'}
        )

        assert response.status_code == 422
        # Read as a browser reads JSON: a bare NaN in the answer fails the test.
        assert json.loads(response.content, parse_constant=pytest.fail)['detail']

    def test_unknown_run_is_404(self, client: TestClient) -> None:
        assert client.get('/api/runs/nope').status_code == 404

    def test_every_run_is_reachable_a_page_at_a_time(self, tmp_path: Path) -> None:
        newest_first = [run.id for run in _judged(tmp_path / 'console.db', 'two_sum', 201)]
        client = make_client(tmp_path)

        everything = client.get('/api/runs').json()
        first = client.get('/api/runs?limit=25').json()
        last = client.get('/api/runs?offset=200&limit=25').json()

        assert everything['total'] == 201
        assert [r['id'] for r in everything['runs']] == newest_first
        assert (first['total'], [r['id'] for r in first['runs']]) == (201, newest_first[:25])
        assert (last['total'], [r['id'] for r in last['runs']]) == (201, newest_first[200:])

    def test_filters_apply_to_the_page_and_the_total(self, tmp_path: Path) -> None:
        db = tmp_path / 'console.db'
        _judged(db, 'fizzbuzz', 201)
        evaluation = _judged(db, 'two_sum', 30)
        two_sum = [run.id for run in evaluation]
        client = make_client(tmp_path)

        by_env = client.get('/api/runs?environment=two_sum&status=completed&offset=25').json()
        by_group = client.get(f'/api/runs?group_id={evaluation[0].group_id}&limit=10').json()
        none = client.get('/api/runs?environment=two_sum&status=queued&limit=10').json()

        assert (by_env['total'], [r['id'] for r in by_env['runs']]) == (30, two_sum[25:])
        assert (by_group['total'], [r['id'] for r in by_group['runs']]) == (30, two_sum[:10])
        assert none == {'runs': [], 'total': 0}

    def test_restart_fails_unfinished_runs(self, tmp_path: Path) -> None:
        spec = RunSpec(
            environment='fizzbuzz', solution='pass', reference=False, environment_sha256='h'
        )
        store = RunStore(tmp_path / 'console.db')
        (run,) = store.create_group([spec], 'local', 'local')

        response = make_client(tmp_path).get(f'/api/runs/{run.id}')

        # Stored failed, with no verdict, so the UI leaves it out.
        assert response.status_code == 404
        assert response.json()['detail'] == f'Run {run.id} not found'
        stored = store.get(run.id)
        assert stored.status == 'failed'
        assert stored.error_type == 'interrupted'
        assert stored.error == 'The DeepGym UI stopped before this run finished.'


class TestPageBounds:
    """An offset, a limit or a frame number goes to SQLite, whose integers end at 2**63 - 1."""

    ROUTES = ['runs', 'jobs', 'episodes', 'tasksets']

    @pytest.mark.parametrize('route', ROUTES)
    @pytest.mark.parametrize('param', ['offset', 'limit'])
    def test_an_offset_or_limit_past_sqlite_is_refused(
        self, tmp_path: Path, route: str, param: str
    ) -> None:
        response = make_client(tmp_path).get(f'/api/{route}', params={param: 2**63})

        assert response.status_code == 422

    @pytest.mark.parametrize('route', ROUTES)
    def test_the_largest_offset_and_limit_are_accepted(self, tmp_path: Path, route: str) -> None:
        bound = 2**63 - 1

        response = make_client(tmp_path).get(
            f'/api/{route}', params={'offset': bound, 'limit': bound}
        )

        assert (response.status_code, response.json()['total']) == (200, 0)

    @pytest.mark.parametrize(
        ('frame', 'code'), [(2**63, 422), (-(2**63) - 1, 422), (-1, 422), (2**63 - 1, 404)]
    )
    def test_an_episode_frame_number_is_checked_before_sqlite(
        self, tmp_path: Path, frame: int, code: int
    ) -> None:
        response = make_client(tmp_path).get(f'/api/episodes/nope/frames/{frame}/screenshot')

        assert response.status_code == code


def _seed_runs(db: Path) -> None:
    """Six finished runs: four in the last day, one the day before, one four days ago.

    Of the two timeouts in the last day, the solution's is a judged 0; the sandbox's has
    no verdict, so the stats leave it out. The API never lists a starter example's runs:
    mine/fizzbuzz is a gym of your own.
    """
    store = RunStore(db)
    # environment, score, error_type, duration_ms, hours ago
    plan = [
        ('mine/fizzbuzz', 1.0, None, 100.0, 1),
        ('mine/fizzbuzz', 0.4, None, 300.0, 2),
        ('two_sum', 0.0, 'solution_timeout', 50.0, 3),
        ('two_sum', 0.0, 'timeout', 50.0, 3),
        ('mine/fizzbuzz', 1.0, None, 100.0, 30),
        ('two_sum', 1.0, None, 100.0, 100),
    ]
    specs = [
        RunSpec(environment=env, solution='pass', reference=True, environment_sha256='h')
        for env, *_ in plan
    ]
    runs = store.create_group(specs, 'local', 'local')
    now = datetime.now(timezone.utc)
    for run, (_, score, error_type, duration_ms, hours_ago) in zip(runs, plan):
        result = RunResult(
            score=score,
            passed=score == 1.0,
            output='',
            stderr='',
            exit_code=0,
            execution_time_ms=duration_ms,
            sandbox_id='local',
            error_type=error_type,
        )
        store.complete(run.id, result, duration_ms)
        with connect(db) as conn:
            created_at = (now - timedelta(hours=hours_ago)).isoformat()
            conn.execute('UPDATE runs SET created_at = ? WHERE id = ?', (created_at, run.id))


class TestRunStats:
    @pytest.fixture()
    def stats_client(self, tmp_path: Path) -> TestClient:
        _seed_runs(tmp_path / 'console.db')
        return make_client(tmp_path)

    def test_window_totals_and_previous_window(self, stats_client: TestClient) -> None:
        stats = stats_client.get('/api/runs/stats?hours=24').json()

        current = stats['current']
        assert [current[key] for key in ('runs', 'finished', 'passed', 'errors')] == [3, 3, 1, 1]
        # The solution's timeout is a judged 0; the sandbox's, with no verdict, is left out.
        assert current['mean_score'] == pytest.approx((1.0 + 0.4 + 0.0) / 3)
        assert current['judged_mean_score'] == current['mean_score']
        assert current['pass_rate'] == pytest.approx(1 / 3)
        assert (current['judged_count'], current['no_verdict_count']) == (3, 0)
        assert current['mean_duration_ms'] == pytest.approx(150.0)
        assert (stats['previous']['runs'], stats['previous']['passed']) == (1, 1)
        assert stats['hours'] == 24

    def test_window_breakdowns(self, stats_client: TestClient) -> None:
        stats = stats_client.get('/api/runs/stats?hours=24').json()

        assert stats['score_bins'] == [1, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        assert stats['error_types'] == [{'error_type': 'solution_timeout', 'count': 1}]
        by_env = {env['environment']: env for env in stats['environments']}
        assert by_env.keys() == {'mine/fizzbuzz', 'two_sum'}
        assert (by_env['mine/fizzbuzz']['runs'], by_env['mine/fizzbuzz']['passed']) == (2, 1)
        assert by_env['mine/fizzbuzz']['mean_duration_ms'] == pytest.approx(200.0)
        assert by_env['two_sum']['errors'] == 1

    def test_without_hours_covers_every_run(self, stats_client: TestClient) -> None:
        stats = stats_client.get('/api/runs/stats').json()
        assert stats['current']['runs'] == 5
        assert stats['previous'] is None

    def test_filters_apply(self, stats_client: TestClient) -> None:
        stats = stats_client.get('/api/runs/stats?hours=24&environment=mine/fizzbuzz').json()
        assert stats['current']['runs'] == 2
        assert stats['error_types'] == []

    def test_empty_window(self, tmp_path: Path) -> None:
        stats = make_client(tmp_path).get('/api/runs/stats?hours=24').json()
        assert stats['current'] == {'runs': 0, 'finished': 0, 'passed': 0, 'errors': 0,
                                    'mean_score': None, 'mean_duration_ms': None,
                                    'judged_count': 0, 'no_verdict_count': 0,
                                    'judged_mean_score': None, 'pass_rate': None}  # fmt: skip
        assert stats['score_bins'] == [0] * 10

    def test_run_without_a_verdict_is_left_out_of_the_stats(self, tmp_path: Path) -> None:
        store = RunStore(tmp_path / 'console.db')
        spec = RunSpec(
            environment='fizzbuzz', solution='pass', reference=True, environment_sha256='h'
        )
        specs = [spec] * 3
        judged, crashed, silent = store.create_group(specs, 'local', 'local')
        result = RunResult(score=1.0, passed=True, output='', stderr='', exit_code=0,
                           execution_time_ms=1.0, sandbox_id='local')  # fmt: skip
        unjudged = {'score': 0.0, 'passed': False, 'exit_code': 2}
        store.complete(judged.id, result, 1.0)
        store.complete(
            crashed.id, result.model_copy(update={**unjudged, 'error_type': 'timeout'}), 1.0
        )
        store.complete(silent.id, result.model_copy(update=unjudged), 1.0)

        stats = store.stats({}, hours=None)
        current = stats.current

        assert (current.runs, current.mean_score, current.pass_rate) == (1, 1.0, 1.0)  # not 1/3
        assert (current.judged_mean_score, current.judged_count, current.no_verdict_count) == (
            1.0, 1, 0,
        )  # fmt: skip
        assert (current.errors, stats.error_types) == (0, [])
        # The store keeps both, with no score, under their error types.
        stored = [store.get(run.id) for run in (crashed, silent)]
        assert [(run.score, run.passed, run.error_type) for run in stored] == [
            (None, None, 'timeout'), (None, None, 'verifier_error'),
        ]  # fmt: skip

    def test_window_with_no_judged_run_has_no_mean_or_pass_rate(self, tmp_path: Path) -> None:
        store = RunStore(tmp_path / 'console.db')
        spec = RunSpec(
            environment='fizzbuzz', solution='pass', reference=True, environment_sha256='h'
        )
        _queued, raised = store.create_group([spec] * 2, 'local', 'local')
        store.fail(raised.id, 'provider_error', 'provider unreachable', 1.0)

        current = store.stats({}, hours=None).current

        # The queued run counts; the one that raised has no verdict and is left out.
        assert (current.runs, current.mean_score, current.pass_rate) == (1, None, None)

    def test_each_run_says_whether_it_has_a_verdict(self, tmp_path: Path) -> None:
        store = RunStore(tmp_path / 'console.db')
        spec = RunSpec(
            environment='fizzbuzz', solution='pass', reference=True, environment_sha256='h'
        )
        queued, judged, unjudged, raised = store.create_group([spec] * 4, 'local', 'local')
        result = RunResult(score=0.0, passed=False, output='', stderr='', exit_code=1,
                           execution_time_ms=1.0, sandbox_id='local')  # fmt: skip
        store.complete(judged.id, result, 1.0)
        store.complete(unjudged.id, result.model_copy(update={'exit_code': 2}), 1.0)
        store.fail(raised.id, 'provider_error', 'provider unreachable', 1.0)

        listed = {run.id: run.model_dump(mode='json') for run in store.page({}, 0, None).runs}

        verdicts = {run_id: run['has_verdict'] for run_id, run in listed.items()}
        assert verdicts == {queued.id: None, judged.id: True}  # the judged 0 is a verdict
        # The page leaves out the two without one; the store keeps them, saying so.
        stored = [store.get(run.id) for run in (unjudged, raised)]
        assert [(run.has_verdict, run.score) for run in stored] == [(False, None), (False, None)]
        assert {run['environment_sha256'] for run in listed.values()} == {'h'}

    def test_group_by_provider_totals_each_provider_in_one_answer(self, tmp_path: Path) -> None:
        store = RunStore(tmp_path / 'console.db')
        spec = RunSpec(
            environment='two_sum', solution='pass', reference=True, environment_sha256='h'
        )
        result = RunResult(score=1.0, passed=True, output='', stderr='', exit_code=0,
                           execution_time_ms=1.0, sandbox_id='sb')  # fmt: skip
        half = result.model_copy(update={'score': 0.5, 'passed': False, 'exit_code': 1})
        slow = result.model_copy(
            update={'score': 0.0, 'passed': False, 'error_type': 'solution_timeout'}
        )
        passed, failed = store.create_group([spec] * 2, 'docker', 'docker')
        timed_out, crashed = store.create_group([spec] * 2, 'local', 'local')
        store.complete(passed.id, result, 100.0)
        store.complete(failed.id, half, 300.0)
        store.complete(timed_out.id, slow, 50.0)
        store.fail(crashed.id, 'timeout', 'took too long', 50.0)
        client = make_client(tmp_path)

        stats = client.get('/api/runs/stats?group_by=provider').json()

        # One row per provider with a run, by name, each the totals its own filter gives.
        providers = stats['providers']
        assert [row['provider'] for row in providers] == ['docker', 'local']
        for row in providers:
            alone = client.get(f'/api/runs/stats?provider={row["provider"]}').json()['current']
            assert row == {'provider': row['provider'], **alone}
        docker, local = providers
        assert [docker[key] for key in ('runs', 'passed', 'mean_score', 'pass_rate')] == [
            2, 1, 0.75, 0.5,
        ]  # fmt: skip
        # The local run that raised has no verdict: left out.
        assert (docker['mean_duration_ms'], local['runs'], local['errors']) == (200.0, 1, 1)
        ungrouped = client.get('/api/runs/stats').json()
        assert ungrouped['providers'] is None
        assert stats == {**ungrouped, 'providers': providers}

    def test_group_by_provider_keeps_the_window_and_the_filters(
        self, stats_client: TestClient, tmp_path: Path
    ) -> None:
        store = RunStore(tmp_path / 'console.db')
        spec = RunSpec(
            environment='two_sum', solution='pass', reference=True, environment_sha256='h'
        )
        (old,) = store.create_group([spec], 'docker', 'docker')
        with connect(tmp_path / 'console.db') as conn:
            long_ago = (datetime.now(timezone.utc) - timedelta(hours=48)).isoformat()
            conn.execute('UPDATE runs SET created_at = ? WHERE id = ?', (long_ago, old.id))

        ever = stats_client.get('/api/runs/stats?group_by=provider').json()
        day = stats_client.get('/api/runs/stats?group_by=provider&hours=24').json()
        one = stats_client.get('/api/runs/stats?group_by=provider&environment=mine/fizzbuzz').json()

        runs = [
            {row['provider']: row['runs'] for row in stats['providers']}
            for stats in (ever, day, one)
        ]
        # A provider with no run in the window, or none that matches the filters, has no row.
        assert runs == [{'docker': 1, 'local': 5}, {'local': 3}, {'local': 3}]
        assert day['providers'][0] == {'provider': 'local', **day['current']}

    @pytest.mark.parametrize(
        'query',
        [
            'hours=0',
            'hours=-1',
            'status=nope',
            'group_by=environment',
            'group_by=',
            'groupby=provider',
            'group_by=provider&group_by=provider',
        ],
    )
    def test_rejects_bad_queries(self, stats_client: TestClient, query: str) -> None:
        assert stats_client.get(f'/api/runs/stats?{query}').status_code == 422


class TestLocalExecPolicy:
    """Without --allow-local-exec only shipped reference solutions run on this machine."""

    def test_custom_local_solution_is_refused(self, tmp_path: Path) -> None:
        client = make_client(tmp_path)
        body = {'environments': ['reverse_string'], 'mode': 'local', 'solution': REVERSE_WRONG}

        response = client.post('/api/runs', json=body)

        assert response.status_code == 400
        assert 'restart deepgym console with --allow-local-exec' in response.json()['detail']
        assert 'docker' in response.json()['detail']
        assert client.get('/api/runs').json() == {'runs': [], 'total': 0}

    def test_reference_still_runs_locally(self, tmp_path: Path) -> None:
        client = make_client(tmp_path)
        response = client.post('/api/runs', json={'environments': ['fizzbuzz'], 'mode': 'local'})
        assert response.status_code == 202

    @pytest.mark.parametrize('allowed', [True, False])
    def test_config_reports_policy(self, tmp_path: Path, allowed: bool) -> None:
        config = make_client(tmp_path, allow_local_exec=allowed).get('/api/runs/config').json()
        assert config == {'local_custom_code': allowed}


class TestSandboxes:
    def test_lists_local_providers(self, client: TestClient) -> None:
        listing = client.get('/api/sandboxes').json()
        assert [p['provider'] for p in listing] == ['apple', 'docker']
        for provider in listing:
            assert provider['available'] or provider['error']

    @pytest.mark.parametrize('name', ['not-ours', 'deepgym-x;rm', 'deepgym-', 'my-deepgym-ab12'])
    def test_kill_refuses_other_names(self, client: TestClient, name: str) -> None:
        response = client.delete(f'/api/sandboxes/docker/{name}')
        assert response.status_code == 400
        assert 'not a DeepGym sandbox' in response.json()['detail']

    def test_kill_refuses_unknown_provider(self, client: TestClient) -> None:
        assert client.delete('/api/sandboxes/modal/deepgym-ab12').status_code == 422

    def test_parse_docker_listing(self) -> None:
        line = {'Names': 'deepgym-ab12', 'Image': 'python:3.12-slim', 'State': 'running',
                'CreatedAt': '2026-10-12 10:00:00 +0000 UTC'}  # fmt: skip
        (box,) = DockerContainer._parse_listing(json.dumps(line) + '\n')
        assert (box.id, box.image, box.state) == ('deepgym-ab12', 'python:3.12-slim', 'running')

    def test_parse_apple_listing(self) -> None:
        rows = [
            {'id': name, 'status': {'state': 'running', 'startedDate': '2026-10-12T10:00:00Z'},
             'configuration': {'image': {'reference': 'docker.io/library/python:3.12-slim'}}}
            for name in ('deepgym-ab12', 'someone-else')
        ]  # fmt: skip
        boxes = AppleContainer._parse_listing(json.dumps(rows))
        assert [box.id for box in boxes] == ['deepgym-ab12', 'someone-else']
        assert boxes[0].started == '2026-10-12T10:00:00Z'


class TestQA:
    def test_reads_reports_written_by_deepgym_qa(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'qa'))
        for env, day, ok in [('todo_list', 1, True), ('two_sum', 3, False), ('cyber/x', 2, True)]:
            checks = [
                QACheck(name='reference_passes', status='pass', details='1.00 x3'),
                QACheck(name='empty_fails', status='pass' if ok else 'fail', details='0.00'),
            ]
            created_at = datetime(2026, 10, day, tzinfo=timezone.utc)
            write_report(QAReport(environment=env, checks=checks, created_at=created_at))
            _judged(tmp_path / 'console.db', env, 1)  # a gym you ran (tests/test_console_yours.py)
        (tmp_path / 'qa' / 'broken.json').write_text('{not json')

        reports = client.get('/api/qa').json()
        todo_list = client.get('/api/qa?environment=todo_list').json()

        assert [r['environment'] for r in reports] == ['two_sum', 'cyber/x', 'todo_list']
        assert [(r['status'], r['passed']) for r in reports] == [
            ('fail', False),
            ('pass', True),
            ('pass', True),
        ]
        assert reports[0]['checks'][1] == {
            'name': 'empty_fails',
            'status': 'fail',
            'passed': False,
            'details': '0.00',
            'score': None,
            'no_shortcut_control': False,
            'reason': None,
        }
        assert [r['environment'] for r in todo_list] == ['todo_list']

    def test_sends_a_check_score_and_none_for_a_report_saved_before_scores(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'qa'))
        paid = QACheck(name='empty_fails', status='fail', details='score 0.25', score=0.25)
        write_report(QAReport(environment='newer', checks=[paid]))
        check = {'name': 'empty_fails', 'status': 'pass', 'passed': True, 'details': 'score 0.00'}
        older = {'environment': 'older', 'checks': [check], 'created_at': '2026-10-01T00:00:00Z'}
        (tmp_path / 'qa' / 'older.json').write_text(json.dumps(older), encoding='utf-8')
        for gym in ('newer', 'older'):
            _judged(tmp_path / 'console.db', gym, 1)  # gyms you ran

        reports = client.get('/api/qa').json()

        assert {r['environment']: r['checks'][0]['score'] for r in reports} == {
            'newer': 0.25,
            'older': None,  # unknown, never read out of the details text
        }

    def test_missing_dir_is_empty(self, client: TestClient) -> None:
        assert client.get('/api/qa').json() == []

    def test_rules_gives_the_version_this_build_stamps_on_its_reports(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'qa'))
        write_report(QAReport.from_run('todo_list', []))
        _judged(tmp_path / 'console.db', 'todo_list', 1)  # a gym you ran

        rules = client.get('/api/qa/rules')
        (report,) = client.get('/api/qa').json()

        assert rules.status_code == 200
        assert rules.json() == {'rules_version': report['rules_version']}
