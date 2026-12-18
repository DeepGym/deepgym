"""Tests for the leaderboard of one environment, over real traces and runs."""

from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym import DeepGym
from deepgym import registry as registry_module
from deepgym.console.leaderboard import (
    Attempt,
    collect_attempts,
    environment_leaderboard,
    leaderboard,
)
from deepgym.console.schemas import Solver
from deepgym.traces import TraceSummary, read_summary, write_trace
from tests.console_client import make_client
from tests.test_console_tasksets import LOG, WEB, _board, _episode
from tests.test_dataset import _trace


@pytest.fixture(scope='module')
def board(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[TestClient, str]]:
    with _board(tmp_path_factory.mktemp('board')) as made:
        yield made


class TestEnvironmentLeaderboard:
    def test_rows_ranked_with_hand_computed_metrics(self, board: tuple[TestClient, str]) -> None:
        client, _ = board

        data = client.get(f'/api/environments/{LOG}/leaderboard').json()

        rows = {(row['solver']['kind'], row['solver']['model']): row for row in data['rows']}
        # On the log triage alone model-a's 0.67 beats model-b's 0.5.
        assert list(rows) == [
            ('reference', None),
            ('model', 'model-a'),
            ('model', 'model-b'),
            ('pasted', None),
        ]
        assert data['unreadable_traces'] == 0
        a = rows['model', 'model-a']
        totals = a['totals']
        assert (totals['attempts'], totals['judged'], totals['passed']) == (3, 3, 2)
        assert totals['mean_score'] == pytest.approx(2 / 3)
        assert totals['mean_steps'] == pytest.approx(4 / 3)
        assert [(p['k'], p['value'], p['environments']) for p in totals['pass_at']] == [
            (1, pytest.approx(2 / 3), 1),
            (3, 1.0, 1),  # n=3, c=2: any three attempts hold a pass
            (5, None, 0),
            (10, None, 0),
        ]
        assert (a['environments_covered'], a['environments']) == (
            1,
            [{'environment': LOG, 'totals': totals}],
        )
        pasted = rows['pasted', None]['totals']  # its run without a verdict is no attempt
        assert (pasted['attempts'], pasted['no_verdict'], pasted['mean_score']) == (1, 0, 0.0)

    @pytest.mark.parametrize('environment', [LOG, WEB])
    def test_rows_are_those_of_a_task_set_of_only_it(
        self, board: tuple[TestClient, str], environment: str
    ) -> None:
        client, _ = board
        created = client.post(
            '/api/tasksets', json={'name': 'One', 'environments': [environment]}
        ).json()
        expected = client.get(f'/api/tasksets/{created["id"]}/leaderboard').json()
        client.delete(f'/api/tasksets/{created["id"]}')

        response = client.get(f'/api/environments/{environment}/leaderboard')

        assert response.status_code == 200
        assert response.json() == expected
        assert expected['rows']  # not two empty boards

    def test_a_folder_one_environment_has_is_that_environment(
        self, board: tuple[TestClient, str]
    ) -> None:
        client, _ = board
        expected = client.get(f'/api/environments/{WEB}/leaderboard').json()

        response = client.get('/api/environments/web_path_traversal_toy/leaderboard')

        assert (response.status_code, response.json()) == (200, expected)
        assert {row['environments'][0]['environment'] for row in expected['rows']} == {WEB}

    def test_its_id_in_another_case_has_the_environments_board(
        self, board: tuple[TestClient, str]
    ) -> None:
        client, _ = board
        expected = client.get(f'/api/environments/{LOG}/leaderboard').json()

        response = client.get(f'/api/environments/{LOG.upper()}/leaderboard')

        # The board of the environment the detail route answers with under that name.
        assert client.get(f'/api/environments/{LOG.upper()}').json()['id'] == LOG
        assert expected['rows'] and (response.status_code, response.json()) == (200, expected)

    @pytest.mark.parametrize('name', ['no_such_env_xyz', '.hidden'])
    def test_a_name_the_detail_route_refuses_is_404(
        self, board: tuple[TestClient, str], name: str
    ) -> None:
        client, _ = board
        detail = client.get(f'/api/environments/{name}')

        response = client.get(f'/api/environments/{name}/leaderboard')

        assert detail.status_code == 404
        assert (response.status_code, response.json()) == (404, detail.json())

    def test_refuses_query_parameters(self, board: tuple[TestClient, str]) -> None:
        client, _ = board

        response = client.get(f'/api/environments/{LOG}/leaderboard?variant=1')

        assert response.status_code == 422
        assert 'variant' in response.json()['detail']


def test_a_path_ending_in_leaderboard_is_always_a_leaderboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_dir = tmp_path / 'leaderboard'
    env_dir.mkdir()
    (env_dir / 'task.md').write_text('Rank the players.\n', encoding='utf-8')
    (env_dir / 'verifier.py').write_text('print(\'{"score": 1, "passed": true}\')\n')
    cache = tmp_path / 'environments'
    cache.mkdir()
    monkeypatch.setattr(registry_module, '_get_cache_dir', lambda: cache)
    registry_module.register_benchmark('games', [env_dir], {})
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path / 'traces'))
    _episode(DeepGym(mode='local'), 'games/leaderboard', 'model-a', 'pass')

    with make_client(tmp_path, trace_dir=tmp_path / 'traces') as client:
        own = client.get('/api/environments/games/leaderboard/leaderboard').json()
        parent = client.get('/api/environments/games/leaderboard')
        detail = client.get('/api/environments/games').json()

    rows = own['rows']
    assert [(row['solver']['model'], row['totals']['passed']) for row in rows] == [('model-a', 1)]
    assert rows[0]['environments'][0]['environment'] == 'games/leaderboard'
    # Not the detail of games/leaderboard: the leaderboard of games, a benchmark's name, which
    # the detail route answers as its first environment, games/leaderboard, and so does this.
    assert detail['id'] == 'games/leaderboard'
    assert (parent.status_code, parent.json()) == (200, own)


def test_the_path_of_a_registered_folder_has_that_environments_board(tmp_path: Path) -> None:
    write_trace(_trace('t1', env_name='signup_form'), tmp_path / 'traces' / 't1.jsonl')

    with make_client(tmp_path, trace_dir=tmp_path / 'traces') as client:
        expected = client.get('/api/environments/signup_form/leaderboard').json()
        response = client.get('/api/environments/computer_use/signup_form/leaderboard')
        detail = client.get('/api/environments/computer_use/signup_form').json()

    assert detail['id'] == 'signup_form'
    assert expected['rows'] and (response.status_code, response.json()) == (200, expected)


def test_a_gym_outside_the_registry_has_a_leaderboard_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server loads such a gym by its folder, and its traces name it by that folder."""
    gym = tmp_path / 'environments' / 'word_stats'
    gym.mkdir(parents=True)
    (gym / 'task.md').write_text('Count the words.\n', encoding='utf-8')
    (gym / 'verifier.py').write_text('print(\'{"score": 1, "passed": true}\')\n')
    monkeypatch.setattr(registry_module, '_get_cache_dir', lambda: gym.parent)
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path / 'traces'))
    dg = DeepGym(mode='local')
    _episode(dg, 'word_stats', 'model-a', 'pass')
    _episode(dg, LOG, 'model-b', 'pass')

    with make_client(tmp_path, trace_dir=tmp_path / 'traces') as client:
        detail = client.get('/api/environments/word_stats')
        response = client.get('/api/environments/word_stats/leaderboard')
        (traced,) = client.get('/api/traces', params={'environment': 'word_stats'}).json()['traces']

    assert (detail.status_code, detail.json()['id']) == (200, 'word_stats')
    assert response.status_code == 200
    (row,) = response.json()['rows']
    assert (row['solver']['model'], row['totals']['passed']) == ('model-a', 1)
    assert row['last_attempt_at'] == traced['started_at']
    assert row['environments'] == [{'environment': 'word_stats', 'totals': row['totals']}]


def test_an_environment_board_counts_the_trace_files_it_could_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    traces = tmp_path / 'traces'
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(traces))
    _episode(DeepGym(mode='local'), LOG, 'model-a', 'pass')
    (traces / 'broken.jsonl').write_text('{"event": "start", "trace_id": "x"}\n', encoding='utf-8')

    with make_client(tmp_path, trace_dir=traces) as client:
        data = client.get(f'/api/environments/{LOG}/leaderboard').json()

    assert [row['solver']['model'] for row in data['rows']] == ['model-a']
    assert data['unreadable_traces'] == 1


def test_a_row_says_when_its_solver_last_attempted() -> None:
    solver = Solver(kind='model', agent='react', model='m')
    middle, newest, oldest = (
        Attempt(
            environment='e',
            solver=solver,
            score=1.0,
            passed=True,
            steps=1,
            started_at=datetime(2026, 12, day, tzinfo=timezone.utc),
        )
        for day in (2, 3, 1)
    )

    (row,) = leaderboard(['e'], [middle, newest, oldest])

    assert row.last_attempt_at == newest.started_at


@pytest.fixture()
def folder_traces(tmp_path: Path) -> list[TraceSummary]:
    """A trace by model bare that names its environment x, and one by qualified that names a/x."""
    dg = DeepGym(mode='local')
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path))
        return [
            read_summary(_episode(dg, 'x', 'bare', 'pass')),
            read_summary(_episode(dg, 'a/x', 'qualified', 'pass')),
        ]


def test_shared_folder_names_count_for_neither(folder_traces: list[TraceSummary]) -> None:
    attempts = collect_attempts(['a/x', 'b/x'], folder_traces, [])

    assert [attempt.environment for attempt in attempts] == ['a/x']


@pytest.mark.parametrize(
    ('name', 'registered', 'models'),
    [
        ('a/x', ['a/x'], ['bare', 'qualified']),  # the folder x is a/x's alone
        ('x', ['a/x'], ['bare', 'qualified']),  # so it stands for a/x when asked for, too
        # b/x shares the folder, so x names neither. A task set of a/x alone would count it.
        ('a/x', ['a/x', 'b/x'], ['qualified']),
        ('x', ['a/x', 'b/x'], ['bare']),  # nor does x stand for one of the two when asked for
        ('x', ['coin_change'], ['bare']),  # no registered folder: a gym of its own
    ],
)
def test_an_environment_board_reads_names_among_every_registered_one(
    folder_traces: list[TraceSummary], name: str, registered: list[str], models: list[str]
) -> None:
    rows = environment_leaderboard(name, registered, folder_traces, [])

    assert [row.solver.model for row in rows] == models  # both scored 1.0: a tie, by solver id
