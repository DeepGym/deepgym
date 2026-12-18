"""Tests for task sets: the store and API, and leaderboards over real traces and runs."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym import DeepGym
from deepgym import registry as registry_module
from deepgym.console.leaderboard import Attempt, pass_at_k, task_stats
from deepgym.console.run_store import RunStore
from deepgym.console.schemas import RunSpec, Solver, SolverKind
from deepgym.models import Action, MultiTurnEnvironment, RunResult
from deepgym.traces import AgentMeta
from tests.console_client import make_client

# Scores what the episode wrote to out.txt: pass 1.0, half 0.5 (a fail), anything else 0.
FINAL_VERIFIER = (
    'import json, pathlib\n'
    'out = pathlib.Path("out.txt")\n'
    'score = {"pass": 1.0, "half": 0.5}.get(out.read_text().strip() if out.exists() else "", 0.0)\n'
    'print(json.dumps({"score": score, "passed": score == 1.0}))\n'
)
LOG = 'cyber/cve_2021_44228_log_triage'
HARBOR = Path(__file__).resolve().parent / 'fixtures' / 'harbor'
WEB = 'cyber/web_path_traversal_toy'


def _episode(
    dg: DeepGym, env_name: str, model: str, outcome: str, *, steps: int = 1, verdict: bool = True
) -> Path:
    """Trace a local episode of *env_name* by *model* that writes *outcome* *steps* times.

    Without *verdict* the environment has no final verifier, so the trace has no verdict.
    """
    env = MultiTurnEnvironment(
        name=env_name,
        task='Write the outcome to out.txt',
        final_verifier_code=FINAL_VERIFIER if verdict else '',
        max_steps=4,
    )
    with dg.trace(env, AgentMeta(name='react', model=model)) as tr:
        tr.start()
        for _ in range(steps):
            tr.step(Action(action_type='bash', content=f'echo {outcome} > out.txt'))
        tr.score()
    return tr.path


def _result(score: float, passed: bool) -> RunResult:
    return RunResult(
        score=score,
        passed=passed,
        output='',
        stderr='',
        exit_code=0 if passed else 1,
        execution_time_ms=1.0,
        sandbox_id='local',
    )


@contextmanager
def _board(root: Path) -> Iterator[tuple[TestClient, str]]:
    """A console with traces by two models, reference and pasted runs, and a task set of
    the log triage and web_path_traversal_toy; yields the client and the task set id.

    model-a: log pass (2 steps), fail, pass; web no verdict.
    model-b: log half (a 0.5 fail); web pass.
    Runs on the log triage: a reference that passed, a pasted solution that failed and one
    that failed without a verdict, and a queued reference run. A model-a trace of another
    environment. The two without a verdict are no attempts.
    """
    traces = root / 'traces'
    dg = DeepGym(mode='local')
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('DEEPGYM_TRACES_DIR', str(traces))
        _episode(dg, LOG, 'model-a', 'pass', steps=2)
        _episode(dg, LOG, 'model-a', 'fail')
        _episode(dg, LOG, 'model-a', 'pass')
        _episode(dg, 'web_path_traversal_toy', 'model-a', 'pass', verdict=False)
        _episode(dg, LOG, 'model-b', 'half')
        _episode(dg, WEB, 'model-b', 'pass')
        _episode(dg, 'fizzbuzz', 'model-a', 'pass')
    with make_client(root, trace_dir=traces) as client:
        reference, unjudged, _queued, pasted = RunStore(root / 'console.db').create_group(
            [
                RunSpec(environment=LOG, solution='ref', reference=True, environment_sha256='h'),
                RunSpec(environment=LOG, solution='mine', reference=False, environment_sha256='h'),
                RunSpec(environment=LOG, solution='ref', reference=True, environment_sha256='h'),
                RunSpec(environment=LOG, solution='mine', reference=False, environment_sha256='h'),
            ],
            'local',
            'local',
        )
        store = RunStore(root / 'console.db')
        store.complete(reference.id, _result(1.0, True), 5.0)
        store.fail(unjudged.id, 'sandbox_error', 'sandbox vanished', 5.0)
        store.complete(pasted.id, _result(0.0, False), 5.0)
        created = client.post(
            '/api/tasksets', json={'name': 'Mixed', 'environments': [LOG, WEB]}
        ).json()
        yield client, created['id']


@pytest.fixture(scope='module')
def board(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[TestClient, str]]:
    with _board(tmp_path_factory.mktemp('board')) as made:
        yield made


class TestPassAtK:
    @pytest.mark.parametrize(
        ('n', 'c', 'k', 'expected'),
        [
            (4, 1, 1, 0.25),  # pass@1 is c/n
            (5, 1, 3, 0.6),  # 1 - C(4,3)/C(5,3) = 1 - 4/10
            (10, 3, 5, 1 - 21 / 252),  # 1 - C(7,5)/C(10,5)
            (3, 2, 3, 1.0),  # fewer than k failures: every draw has a pass
            (10, 0, 5, 0.0),
            (5, 5, 5, 1.0),
        ],
    )
    def test_hand_computed(self, n: int, c: int, k: int, expected: float) -> None:
        assert pass_at_k(n, c, k) == pytest.approx(expected)

    def test_fewer_attempts_than_k_is_none(self) -> None:
        assert pass_at_k(2, 1, 3) is None
        assert pass_at_k(0, 0, 1) is None

    def test_large_counts_stay_exact(self) -> None:
        assert pass_at_k(4000, 2000, 10) == pytest.approx(1 - 0.5**10, abs=1e-3)


class TestLeaderboard:
    def test_rows_ranked_with_hand_computed_metrics(self, board: tuple[TestClient, str]) -> None:
        client, taskset_id = board

        data = client.get(f'/api/tasksets/{taskset_id}/leaderboard').json()

        rows = {(row['solver']['kind'], row['solver']['model']): row for row in data['rows']}
        # By mean score: model-b's 0.75 beats model-a's 0.67, though its pass@1 is lower.
        assert list(rows) == [
            ('reference', None),
            ('model', 'model-b'),
            ('model', 'model-a'),
            ('pasted', None),
        ]
        assert data['unreadable_traces'] == 0
        a = rows['model', 'model-a']
        assert a['solver']['agent'] == 'react'
        assert a['environments_covered'] == 1  # its web trace has no verdict: no attempt
        totals = a['totals']
        assert (totals['attempts'], totals['judged'], totals['passed']) == (3, 3, 2)
        assert (totals['no_verdict'], totals['no_verdict_rate']) == (0, 0.0)
        assert totals['mean_score'] == pytest.approx(2 / 3)
        assert totals['mean_steps'] == pytest.approx(4 / 3)
        assert [(p['k'], p['value'], p['environments']) for p in totals['pass_at']] == [
            (1, pytest.approx(2 / 3), 1),  # web has no attempt
            (3, 1.0, 1),  # log: n=3, c=2
            (5, None, 0),
            (10, None, 0),
        ]
        log, web = a['environments']
        assert (log['environment'], web['environment']) == (LOG, WEB)
        assert (web['totals']['attempts'], web['totals']['judged']) == (0, 0)
        assert web['totals']['mean_score'] is None

    def test_pass_at_1_averages_environments(self, board: tuple[TestClient, str]) -> None:
        client, taskset_id = board

        rows = client.get(f'/api/tasksets/{taskset_id}/leaderboard').json()['rows']

        b = next(row for row in rows if row['solver']['model'] == 'model-b')['totals']
        assert (b['attempts'], b['judged'], b['passed'], b['mean_score']) == (2, 2, 1, 0.75)
        assert b['pass_at'][0] == {'k': 1, 'value': 0.5, 'environments': 2}

    def test_console_runs_are_reference_and_pasted_rows(
        self, board: tuple[TestClient, str]
    ) -> None:
        client, taskset_id = board

        rows = client.get(f'/api/tasksets/{taskset_id}/leaderboard').json()['rows']

        reference, pasted = rows[0], rows[-1]
        assert reference['solver'] == {
            'kind': 'reference',
            'agent': None,
            'model': None,
            'id': '["reference", null, null]',
        }
        assert (reference['totals']['attempts'], reference['totals']['mean_score']) == (1, 1.0)
        assert reference['totals']['mean_steps'] is None  # the queued run is not an attempt
        assert pasted['solver']['kind'] == 'pasted'
        # The judged run: the one without a verdict is no attempt.
        assert (pasted['totals']['attempts'], pasted['totals']['no_verdict']) == (1, 0)
        assert pasted['totals']['mean_score'] == 0.0

    def test_tasks_total_every_solver(self, board: tuple[TestClient, str]) -> None:
        client, taskset_id = board

        log, web = client.get(f'/api/tasksets/{taskset_id}/tasks').json()['environments']

        assert log['environment'] == LOG
        assert (log['totals']['attempts'], log['totals']['judged']) == (6, 6)
        assert log['totals']['mean_score'] == pytest.approx((1 + 0 + 1 + 0.5 + 1 + 0) / 6)
        assert log['pass_rate'] == pytest.approx(3 / 6)
        assert log['score_bins'] == [2, 0, 0, 0, 0, 1, 0, 0, 0, 3]
        assert log['last_attempt_at'] is not None
        assert (web['totals']['attempts'], web['totals']['judged'], web['pass_rate']) == (1, 1, 1.0)
        assert web['score_bins'] == [0] * 9 + [1]

    def test_a_task_counts_its_reference_scores_apart(self, board: tuple[TestClient, str]) -> None:
        client, taskset_id = board

        log, web = client.get(f'/api/tasksets/{taskset_id}/tasks').json()['environments']

        # One reference run finished, with full marks; the queued one is no attempt.
        assert log['reference_score_bins'] == [0] * 9 + [1]
        assert web['reference_score_bins'] == [0] * 10  # its pass is a model's

    def test_list_shows_attempts_and_best_model(self, board: tuple[TestClient, str]) -> None:
        client, taskset_id = board

        page = client.get('/api/tasksets').json()

        summary = next(item for item in page['tasksets'] if item['id'] == taskset_id)
        assert summary['attempts'] == 7  # not the fizzbuzz trace, nor the two without a verdict
        assert summary['best_model']['model'] == 'model-b'  # the reference is not a model
        assert summary['best_mean_score'] == 0.75

    def test_each_task_set_counts_only_its_environments(
        self, board: tuple[TestClient, str]
    ) -> None:
        client, _ = board
        created = client.post(
            '/api/tasksets', json={'name': 'Other', 'environments': ['fizzbuzz', 'reverse_string']}
        ).json()

        rows = client.get(f'/api/tasksets/{created["id"]}/leaderboard').json()['rows']
        tasks = client.get(f'/api/tasksets/{created["id"]}/tasks').json()['environments']
        client.delete(f'/api/tasksets/{created["id"]}')

        assert [row['solver']['model'] for row in rows] == ['model-a']
        assert rows[0]['environments_covered'] == 1
        assert [task['totals']['attempts'] for task in tasks] == [1, 0]
        assert tasks[1]['last_attempt_at'] is None and tasks[1]['pass_rate'] is None


def test_task_stats_count_only_reference_runs_apart() -> None:
    def attempt(kind: SolverKind, score: float) -> Attempt:
        return Attempt(
            environment='x',
            solver=Solver(kind=kind),
            score=score,
            passed=score == 1.0,
            steps=None,
            started_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )

    attempts = [attempt('reference', 1.0), attempt('pasted', 0.0), attempt('model', 0.5)]

    [stats] = task_stats(['x'], attempts)

    assert stats.score_bins == [1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
    # A pasted solution is a console run too, and no reference.
    assert stats.reference_score_bins == [0] * 9 + [1]


class TestStore:
    @pytest.fixture()
    def client(self, tmp_path: Path) -> Iterator[TestClient]:
        with make_client(tmp_path, trace_dir=tmp_path / 'traces') as test_client:
            yield test_client

    def test_create_get_update_delete(self, client: TestClient) -> None:
        created = client.post(
            '/api/tasksets',
            json={'name': '  Coding  ', 'description': 'warm-up', 'environments': [LOG, WEB]},
        )
        assert created.status_code == 201
        taskset = created.json()
        assert (taskset['name'], taskset['environments']) == ('Coding', [LOG, WEB])
        assert client.get(f'/api/tasksets/{taskset["id"]}').json() == taskset

        updated = client.patch(
            f'/api/tasksets/{taskset["id"]}', json={'environments': [WEB, LOG], 'name': None}
        ).json()
        assert (updated['name'], updated['description']) == ('Coding', 'warm-up')
        assert updated['environments'] == [WEB, LOG]
        assert updated['updated_at'] > taskset['updated_at']
        assert updated['created_at'] == taskset['created_at']

        assert client.delete(f'/api/tasksets/{taskset["id"]}').status_code == 204
        assert client.get(f'/api/tasksets/{taskset["id"]}').status_code == 404
        assert client.delete(f'/api/tasksets/{taskset["id"]}').status_code == 404

    def test_pages_most_recently_updated_first(self, client: TestClient) -> None:
        ids = [
            client.post('/api/tasksets', json={'name': f's{i}', 'environments': [LOG]}).json()['id']
            for i in range(3)
        ]
        client.patch(f'/api/tasksets/{ids[0]}', json={'description': 'touched'})

        first = client.get('/api/tasksets?offset=0&limit=2').json()
        second = client.get('/api/tasksets?offset=2&limit=2').json()

        assert (first['total'], second['total']) == (3, 3)
        listed = [item['id'] for item in first['tasksets'] + second['tasksets']]
        assert listed == [ids[0], ids[2], ids[1]]
        assert first['tasksets'][0]['attempts'] == 0
        assert first['tasksets'][0]['best_model'] is None

    @pytest.mark.parametrize(
        'body',
        [
            {'name': '', 'environments': [LOG]},
            {'name': '   ', 'environments': [LOG]},
            {'name': 'x', 'environments': []},
            {'name': 'x', 'environments': [LOG, LOG]},
            {'name': 'x', 'environments': ['not_an_environment']},
            {'environments': [LOG]},
        ],
    )
    def test_rejects_bad_task_sets(self, client: TestClient, body: dict) -> None:
        assert client.post('/api/tasksets', json=body).status_code == 422

    def test_rejects_bad_updates_and_paging(self, client: TestClient) -> None:
        taskset = client.post('/api/tasksets', json={'name': 'x', 'environments': [LOG]}).json()

        for body in ({'name': ' '}, {'environments': []}, {'environments': ['nope']}):
            response = client.patch(f'/api/tasksets/{taskset["id"]}', json=body)
            assert response.status_code == 422, body
        assert client.patch('/api/tasksets/missing', json={'name': 'y'}).status_code == 404
        assert client.get('/api/tasksets?limit=0').status_code == 422
        assert client.get('/api/tasksets?offset=-1').status_code == 422
        for path in ('missing', 'missing/leaderboard', 'missing/tasks'):
            assert client.get(f'/api/tasksets/{path}').status_code == 404


class TestHarborImport:
    @pytest.fixture()
    def client(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
        """A console whose registry cache is a temp folder, so imports never touch ~/.deepgym."""
        cache = tmp_path / 'environments'
        cache.mkdir()
        monkeypatch.setattr(registry_module, '_get_cache_dir', lambda: cache)
        with make_client(tmp_path, trace_dir=tmp_path / 'traces') as test_client:
            yield test_client

    def test_valid_tasks_become_a_task_set(self, client: TestClient) -> None:
        response = client.post(
            '/api/tasksets/harbor-import',
            json={'path': str(HARBOR), 'name': 'fx', 'description': 'fixtures'},
        )

        assert response.status_code == 201
        imported = response.json()
        taskset = imported['taskset']
        assert (taskset['name'], taskset['description']) == ('fx', 'fixtures')
        assert taskset['environments'] == ['fx/hello', 'fx/hello-built']
        assert [task['folder'] for task in imported['invalid']] == ['bad-timeout', 'bad-toml']
        assert all(task['error'] for task in imported['invalid'])
        tasks = client.get(f'/api/tasksets/{taskset["id"]}/tasks').json()['environments']
        assert [task['environment'] for task in tasks] == ['fx/hello', 'fx/hello-built']
        environments = {env['id'] for env in client.get('/api/environments').json()}
        assert {'fx/hello', 'fx/hello-built'} <= environments

    @pytest.mark.parametrize(
        ('path', 'name', 'detail'),
        [
            ('does/not/exist', 'fx', 'not a folder on this machine'),
            ('org/tasks-dataset', 'fx', 'not a folder on this machine'),
            (str(HARBOR / 'invalid'), 'fx', 'No valid Harbor tasks'),
            (str(HARBOR / 'tasks'), 'two words', 'plain folder name'),
        ],
    )
    def test_refused_imports(self, client: TestClient, path: str, name: str, detail: str) -> None:
        response = client.post('/api/tasksets/harbor-import', json={'path': path, 'name': name})

        assert response.status_code == 422
        assert detail in response.json()['detail']
        assert client.get('/api/tasksets').json()['total'] == 0
