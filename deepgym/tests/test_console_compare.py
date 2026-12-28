"""Tests for console run groups: the run-store adapter, GET /api/runs/compare and
GET /api/runs/groups."""

import shutil
import sqlite3
import time
from pathlib import Path

import pytest

from deepgym.compare import Attempt
from deepgym.console import environments as environments_module
from deepgym.console.db import connect
from deepgym.console.run_store import RunStore
from deepgym.console.runner import Runner
from deepgym.console.runs import run_attempt
from deepgym.console.schemas import RunSpec, RunSummary
from deepgym.console.security import TOKEN_HEADER
from deepgym.factory.scaffold import scaffold
from deepgym.harbor import HarborEnvironment
from deepgym.models import Environment, RunResult
from deepgym.registry import load_environment, register_benchmark
from deepgym.traces.schema import environment_sha256
from tests.console_client import make_client

HARBOR_HELLO = Path(__file__).resolve().parent / 'fixtures' / 'harbor' / 'tasks' / 'hello'
# The API leaves out the runs of the starter examples (fizzbuzz itself), so the groups it reads
# are of gyms of your own, such as mine/fizzbuzz.


def _result(score: float, **fields: object) -> RunResult:
    base = {'score': score, 'passed': score == 1.0, 'output': '', 'stderr': '', 'exit_code': 0,
            'execution_time_ms': 1.0, 'sandbox_id': 'local'}  # fmt: skip
    return RunResult.model_validate(base | fields)


def _group(store: RunStore, plan: list[tuple[str, object]], sha: str = 'v1') -> str:
    """Queue one run per (environment, outcome) and finish it as *outcome* says.

    An outcome is a score, a RunResult, ``'fail'`` (the run raised) or ``'queued'``.
    """
    specs = [RunSpec(environment=env, solution='pass', reference=True,
                     environment_sha256=sha) for env, _ in plan]  # fmt: skip
    runs = store.create_group(specs, 'local', 'local')
    for run, (_, outcome) in zip(runs, plan):
        if outcome == 'fail':
            store.fail(run.id, 'sandbox_error', 'boom', 1.0)
        elif isinstance(outcome, RunResult):
            store.complete(run.id, outcome, 1.0)
        elif outcome != 'queued':
            store.complete(run.id, _result(outcome), 1.0)
    return runs[0].group_id


def _attempts(store: RunStore, group_id: str) -> dict[str, Attempt]:
    return {
        run.environment: run_attempt(run)
        for run in store.page({'group_id': group_id}, 0, None).runs
    }


def test_run_attempts(tmp_path: Path) -> None:
    store = RunStore(tmp_path / 'console.db')
    group = _group(
        store,
        [('a', 1.0), ('b', 0.4), ('c', _result(0.0, exit_code=2)), ('d', 'fail'),
         ('e', 'queued'), ('f', _result(0.0, error_type='solution_timeout')),
         ('g', _result(0.6, passed=True)), ('h', _result(1.0, passed=False))],
    )  # fmt: skip

    attempts = _attempts(store, group)

    fields = {key: (a.score, a.has_verdict, a.solved, a.error_type) for key, a in attempts.items()}
    assert fields == {  # c and d have no verdict: left out of the group's runs
        'a': (1.0, True, True, None),
        'b': (0.4, True, False, None),
        'e': (0.0, False, False, 'queued'),
        'f': (0.0, True, False, 'solution_timeout'),  # the model's fault: a judged 0
        'g': (0.6, True, True, None),  # solved is the verifier's pass, as the console counts it
        'h': (1.0, True, False, None),
    }
    assert {attempt.fingerprint for attempt in attempts.values()} == {'v1'}


def test_only_a_completed_run_has_a_verdict() -> None:
    run = RunSummary(id='r', group_id='g', environment='fizzbuzz', mode='local',
                     provider='local', reference=True, status='failed', score=1.0, passed=True,
                     created_at='t')  # fmt: skip

    attempt = run_attempt(run)

    assert (attempt.has_verdict, attempt.solved, attempt.error_type) == (False, False, 'failed')


def test_compare_round_trip(tmp_path: Path) -> None:
    store = RunStore(tmp_path / 'console.db')
    a = _group(store, [('mine/fizzbuzz', 0.0), ('mine/fizzbuzz', 0.0), ('two_sum', 1.0),
                       ('mine/coin_change', 1.0), ('mine/reverse_string', 1.0)])  # fmt: skip
    b = _group(store, [('mine/fizzbuzz', 1.0), ('mine/fizzbuzz', 1.0), ('two_sum', 0.0),
                       ('mine/coin_change', 'queued'), ('word_count', 1.0)])  # fmt: skip
    client = make_client(tmp_path)  # fails the queued run as interrupted, with no verdict

    response = client.get(f'/api/runs/compare?a={a}&b={b}')

    assert response.status_code == 200
    report = response.json()
    rows = {row['key']: row for row in report['tasks']}
    fizzbuzz = rows['mine/fizzbuzz']
    assert (fizzbuzz['flip'], fizzbuzz['b']['attempts']) == ('improved', 2)
    assert rows['two_sum']['flip'] == 'regressed'
    # The interrupted run is left out, so only a ran mine/coin_change.
    assert (report['uncomparable'], report['b']['no_verdict']) == ([], {})
    assert (report['only_a'], report['only_b']) == (
        ['mine/coin_change', 'mine/reverse_string'], ['word_count'],
    )  # fmt: skip
    assert report['significance']['test'] == 'exact_stratified_permutation'
    assert (report['k_limit'], report['k_limit_tasks']) == (1, ['two_sum'])
    assert report['a']['passk']['pass_at_k'] == {'1': 0.5}


def test_compare_flags_a_changed_environment(tmp_path: Path) -> None:
    store = RunStore(tmp_path / 'console.db')
    a = _group(store, [('mine/fizzbuzz', 1.0)], sha='v1')
    b = _group(store, [('mine/fizzbuzz', 1.0)], sha='v2')

    report = make_client(tmp_path).get(f'/api/runs/compare?a={a}&b={b}').json()

    assert (report['changed'], report['compared'], report['significance']) == (
        ['mine/fizzbuzz'], 0, None,
    )  # fmt: skip


def test_compare_minds_no_other_word_for_the_difficulty(
    tmp_path: Path, registry_cache: Path
) -> None:
    """Somebody can write it in after the first runs, as ``deepgym screen`` advises."""
    register_benchmark('mine', [scaffold('gym', 'function', tmp_path)], {'type': 'coding'})
    env = load_environment('mine/gym')
    a, b = (
        _group(
            RunStore(tmp_path / 'console.db'),
            [('mine/gym', 1.0)],
            environment_sha256(env.model_copy(update={'difficulty': word})),
        )
        for word in ('unmeasured', 'hard')
    )

    report = make_client(tmp_path).get(f'/api/runs/compare?a={a}&b={b}').json()

    assert (report['changed'], report['compared']) == ([], 1)


def test_compare_flags_passes_counted_by_two_rules(tmp_path: Path) -> None:
    """The verifier returns no ``passed``: it failed every answer once, now the score decides."""
    store = RunStore(tmp_path / 'console.db')
    before = _group(store, [('mine/fizzbuzz', _result(1.0, passed=False, exit_code=1))])
    now = _group(store, [('mine/fizzbuzz', _result(1.0, metrics={'passed_from': 'score'}))])
    client = make_client(tmp_path)

    report = client.get(f'/api/runs/compare?a={before}&b={now}').json()
    assert (report['changed'], report['compared']) == (['mine/fizzbuzz'], 0)
    assert client.get(f'/api/runs/compare?a={now}&b={now}').json()['compared'] == 1


def test_compare_needs_two_known_groups(tmp_path: Path) -> None:
    group = _group(RunStore(tmp_path / 'console.db'), [('mine/fizzbuzz', 1.0)])
    client = make_client(tmp_path)

    unknown = client.get(f'/api/runs/compare?a={group}&b=nope')

    assert unknown.status_code == 404
    assert unknown.json()['detail'] == 'Run group nope not found'
    assert client.get(f'/api/runs/compare?a={group}&b={group}').json()['compared'] == 1


@pytest.mark.parametrize(
    'query',
    ['a={g}', 'a={g}&b={g}&c=1', 'a={g}&a={g}&b={g}', 'a={g}&B={g}'],
    ids=['missing', 'unknown', 'repeated', 'miscased'],
)
def test_compare_refuses_a_bad_query_with_422(tmp_path: Path, query: str) -> None:
    group = _group(RunStore(tmp_path / 'console.db'), [('fizzbuzz', 1.0)])

    response = make_client(tmp_path).get(f'/api/runs/compare?{query.format(g=group)}')

    assert response.status_code == 422


def test_compare_waits_for_unfinished_groups(tmp_path: Path) -> None:
    client = make_client(tmp_path)  # started first, so it leaves these runs queued
    store = RunStore(tmp_path / 'console.db')
    done = _group(store, [('mine/fizzbuzz', 1.0)])
    busy = _group(store, [('mine/fizzbuzz', 1.0), ('two_sum', 'queued')])

    response = client.get(f'/api/runs/compare?a={done}&b={busy}')

    assert response.status_code == 409
    assert response.json()['detail'] == (
        f'Run group {busy} has 1 runs queued or running; compare it once they finish'
    )


def test_compare_needs_the_launch_token(tmp_path: Path) -> None:
    response = make_client(tmp_path).get('/api/runs/compare?a=x&b=y', headers={TOKEN_HEADER: ''})
    assert response.status_code == 403


def test_groups_lists_every_run_group_newest_first(tmp_path: Path) -> None:
    store = RunStore(tmp_path / 'console.db')
    older = _group(store, [('two_sum', 1.0), ('mine/fizzbuzz', 0.0), ('mine/fizzbuzz', 'queued')])
    newer = _group(store, [('acme/add, v2', 1.0)])  # a name may hold a comma and a slash
    _group(store, [('mine/coin_change', 'queued')])  # failed as interrupted: no run of it is listed
    started = {run.group_id: run.created_at for run in store.page({}, 0, None).runs}

    response = make_client(tmp_path).get('/api/runs/groups')

    assert response.status_code == 200
    assert response.json() == {
        'groups': [
            {
                'group_id': newer,
                'created_at': started[newer],
                'run_count': 1,
                'environments': ['acme/add, v2'],
            },
            {
                'group_id': older,
                'created_at': started[older],
                'run_count': 2,  # the queued run, failed as interrupted, has no verdict
                'environments': ['mine/fizzbuzz', 'two_sum'],
            },
        ],
        'total': 2,
    }


def test_groups_order_by_start_time_then_by_insertion(tmp_path: Path) -> None:
    db = tmp_path / 'console.db'
    store = RunStore(db)
    stored = [_group(store, [('mine/fizzbuzz', 1.0)]) for _ in range(5)]
    # Stored in the order a, b, c, e, d: 'a' started last, then two pairs that started together.
    with sqlite3.connect(db) as conn:
        for name, group_id, day in zip('abced', stored, ('03', '02', '02', '01', '01')):
            conn.execute(
                'UPDATE runs SET group_id = ?, created_at = ? WHERE group_id = ?',
                (name, f'2026-01-{day}T00:00:00+00:00', group_id),
            )
    conn.close()

    groups = make_client(tmp_path).get('/api/runs/groups').json()['groups']

    # Of a pair, the one stored later comes first, whichever way their ids sort.
    assert [group['group_id'] for group in groups] == ['a', 'c', 'b', 'd', 'e']


def test_groups_pages_and_counts_every_group(tmp_path: Path) -> None:
    store = RunStore(tmp_path / 'console.db')
    newest_first = [_group(store, [('fizzbuzz', 1.0), ('two_sum', 1.0)]) for _ in range(5)][::-1]
    client = make_client(tmp_path)

    pages = [
        client.get(f'/api/runs/groups?{query}').json()
        for query in ('limit=2', 'offset=2&limit=2', 'offset=4', 'offset=5&limit=2')
    ]

    assert [[group['group_id'] for group in page['groups']] for page in pages] == [
        newest_first[:2],
        newest_first[2:4],
        newest_first[4:],
        [],
    ]
    assert [page['total'] for page in pages] == [5, 5, 5, 5]  # groups, not their 10 runs


def test_groups_of_an_empty_store(tmp_path: Path) -> None:
    assert make_client(tmp_path).get('/api/runs/groups').json() == {'groups': [], 'total': 0}


@pytest.mark.parametrize(
    'query',
    [
        'status=completed',
        'limit=1&limit=2',
        'limit=0',
        'offset=-1',
        f'offset={2**63}',
        f'limit={2**63}',
    ],
    ids=['unknown', 'repeated', 'no rows', 'negative', 'offset past SQLite', 'limit past SQLite'],
)
def test_groups_refuses_a_bad_query_with_422(tmp_path: Path, query: str) -> None:
    response = make_client(tmp_path).get(f'/api/runs/groups?{query}')

    assert response.status_code == 422


def test_started_runs_keep_the_environment_hash(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        (queued,) = client.post('/api/runs', json={'environments': ['fizzbuzz']}).json()

    expected = environment_sha256(load_environment('fizzbuzz'))
    assert queued['environment_sha256'] == expected
    group = _attempts(RunStore(tmp_path / 'console.db'), queued['group_id'])
    assert group['fizzbuzz'].fingerprint == expected


def test_harbor_task_with_a_binary_test_file_is_queued(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_dir = shutil.copytree(HARBOR_HELLO, tmp_path / 'hello')
    (task_dir / 'tests' / 'blob.bin').write_bytes(b'\xff\xfe\x00\x80')
    env = HarborEnvironment.from_dir(task_dir)
    monkeypatch.setattr(environments_module, 'load_environment', lambda name, variant=0: env)

    with make_client(tmp_path) as client:
        response = client.post('/api/runs', json={'environments': ['hello']})

    assert response.status_code == 202
    assert response.json()[0]['environment_sha256'] == environment_sha256(env)


def test_an_environment_that_cannot_be_hashed_is_a_400(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    verifier = tmp_path / 'verifier.py'
    verifier.write_text('def verify(output):\n    return 1.0\n')
    env = Environment(name='gone', task='t', verifier_path=verifier)
    verifier.unlink()  # the hash reads the verifier's source
    monkeypatch.setattr(environments_module, 'load_environment', lambda name, variant=0: env)

    with make_client(tmp_path, allow_local_exec=True) as client:
        response = client.post('/api/runs', json={'environments': ['gone'], 'solution': 'x'})
        listed = client.get('/api/runs').json()

    assert response.status_code == 400
    detail = response.json()['detail']
    assert detail.startswith("Can't hash gone's environment definition: [Errno 2]"), detail
    assert 'Error calling function' not in detail  # pydantic's wrapper is left out
    assert listed['total'] == 0


def test_a_run_stores_the_hash_of_what_it_ran(tmp_path: Path) -> None:
    store = RunStore(tmp_path / 'console.db')
    runner = Runner(store, allow_local_exec=False)
    env = load_environment('fizzbuzz')
    # As if the verifier changed while the run waited in the queue.
    spec = RunSpec(environment='fizzbuzz', solution=env.reference_solution, reference=True,
                   environment_sha256='hash-when-queued')  # fmt: skip
    try:
        (run,) = runner.submit(runner.client('local'), 'local', [(spec, env)])
        deadline = time.monotonic() + 60
        while store.get(run.id).status not in ('completed', 'failed'):
            assert time.monotonic() < deadline, 'the run did not finish'
            time.sleep(0.1)
    finally:
        runner.shutdown()

    assert store.get(run.id).environment_sha256 == environment_sha256(env)


class _Client:
    """Stands in for DeepGym in the runner: scores every run 1.0, editing the verifier
    file first when asked, as if someone changed it mid-run."""

    backend = 'local'

    def __init__(self, verifier: Path, edit: bool) -> None:
        self._verifier, self._edit = verifier, edit

    def run(self, env: Environment, solution: str) -> RunResult:
        if self._edit:
            self._verifier.write_text('def verify(output):\n    return 0.0\n')
        return _result(1.0)


@pytest.mark.parametrize('edit', [False, True])
def test_a_run_whose_environment_changes_while_it_runs_keeps_no_hash(
    tmp_path: Path, edit: bool
) -> None:
    verifier = tmp_path / 'verifier.py'
    verifier.write_text('def verify(output):\n    return 1.0\n')
    env = Environment(name='edited', task='t', verifier_path=verifier)
    before = environment_sha256(env)
    store = RunStore(tmp_path / 'console.db')
    runner = Runner(store, allow_local_exec=False)
    spec = RunSpec(environment='edited', solution='x', reference=False,
                   environment_sha256=before)  # fmt: skip
    try:
        client = _Client(verifier, edit)
        (run,) = runner.submit(client, 'local', [(spec, env)])  # type: ignore[arg-type]
        deadline = time.monotonic() + 60
        while store.get(run.id).status != 'completed':
            assert time.monotonic() < deadline, 'the run did not finish'
            time.sleep(0.05)
    finally:
        runner.shutdown()

    assert store.get(run.id).environment_sha256 == (None if edit else before)


def test_old_database_gains_the_hash_column_and_stores_verdicts_anew(tmp_path: Path) -> None:
    db = tmp_path / 'console.db'
    judged, unjudged = _result(1.0), _result(0.0, exit_code=2)
    with sqlite3.connect(db) as conn:
        conn.execute(
            'CREATE TABLE runs (id TEXT PRIMARY KEY, group_id TEXT NOT NULL, '
            'environment TEXT NOT NULL, mode TEXT NOT NULL, provider TEXT NOT NULL, '
            'reference INTEGER NOT NULL, solution TEXT NOT NULL, status TEXT NOT NULL, '
            'score REAL, passed INTEGER, error_type TEXT, error TEXT, duration_ms REAL, '
            'result TEXT, created_at TEXT NOT NULL, finished_at TEXT)'
        )
        conn.executemany(
            "INSERT INTO runs VALUES (?, 'g1', ?, 'local', 'local', 1, 'pass', ?, ?, ?, ?, "
            "NULL, 1.0, ?, 't1', 't2')",
            [
                ('r1', 'fizzbuzz', 'completed', 1.0, 1, None, judged.model_dump_json()),
                # Stored before results without a verdict kept no score.
                ('r2', 'two_sum', 'completed', 0.0, 0, None, unjudged.model_dump_json()),
                ('r3', 'coin_change', 'failed', 0.0, 0, 'sandbox_error', None),
                # Rows a whole RunResult no longer validates are read field by field.
                ('r4', 'word_count', 'completed', 1.0, 1, None, 'not json'),
                (
                    'r5',
                    'reverse_string',
                    'completed',
                    0.5,
                    1,
                    None,
                    '{"score": 0.5, "passed": true, "exit_code": 0, "execution_time_ms": "?"}',
                ),
            ],
        )
    conn.close()

    store = RunStore(db)

    # The lists leave out the three without a verdict; the database keeps them.
    assert {run.id for run in store.page({'group_id': 'g1'}, 0, None).runs} == {'r1', 'r5'}
    with connect(db) as conn:
        rows = conn.execute('SELECT * FROM runs').fetchall()
    attempts = [run_attempt(RunSummary.model_validate(dict(row))) for row in rows]
    fields = {a.key: (a.has_verdict, a.solved, a.error_type, a.fingerprint) for a in attempts}
    assert fields == {
        'fizzbuzz': (True, True, None, None),
        'two_sum': (False, False, 'verifier_error', None),
        'coin_change': (False, False, 'sandbox_error', None),
        'word_count': (False, False, 'verifier_error', None),
        'reverse_string': (True, True, None, None),
    }
    assert [(store.get(r).score, store.get(r).passed) for r in ('r2', 'r3')] == [(None, None)] * 2
