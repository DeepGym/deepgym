"""Exercise dispatch, staged gates, and on-disk reports without contacting a provider."""

import json
import sys
from pathlib import Path

import pytest

from deepgym import ComputerUseEnvironment, cli_screen, load_environment
from deepgym.cli import _build_parser, main
from deepgym.screen import ScreenAttempt, policy_outcomes
from deepgym.traces import load_trace
from tests.sdk_stubs import install, openai_sse

pytestmark = pytest.mark.usefixtures('keys')


def test_screen_cli_writes_graded_and_missing_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('deepgym.registry._get_cache_dir', lambda: tmp_path / 'cache')
    scores = {'coin_change': [None, 0.25, 0.75], 'two_sum': [1.0, 1.0, 1.0]}

    def fake_runner(dg, kind, *, allow_model_credentials, host_relay, prices, effort):
        assert dg.backend == 'local' and kind == 'openai-completion'
        assert not allow_model_credentials and not host_relay
        assert prices is None and effort is None

        def attempt(env, model, number):
            assert model == 'test-model'
            value = scores[env.name][number - 1]
            return ScreenAttempt(
                trace_id=f'{env.name}-{number}',
                score=value,
                passed=value == 1 if value is not None else None,
                reason='provider_error' if value is None else None,
            )

        return attempt

    monkeypatch.setattr('deepgym.screen_runner.make_runner', fake_runner)
    argv = [
        'deepgym',
        'screen',
        'coin_change',
        'two_sum',
        '--model',
        'test-model',
        '--attempts',
        '3',
        '--min-valid',
        '2',
        '--mode',
        'local',
        '--allow-local-exec',
        '--keep',
        'keep.txt',
        '--concurrency',  # one attempt at a time finishes the tasks in the order given
        '1',
    ]
    monkeypatch.setattr(sys, 'argv', argv)
    main()
    header, mixed, solved, summary = map(json.loads, Path('screen.jsonl').read_text().splitlines())
    assert header['type'] == 'header' and header['provider'] == 'local'
    assert (summary['type'], summary['attempts'], summary['not_run']) == ('summary', 6, 0)
    assert header['tasks']['coin_change'] == mixed['environment_sha256']
    assert mixed['band'] == 'learnable' and mixed['reward_variance'] == 0.0625
    assert mixed['valid'] == 2 and mixed['no_verdict'] == 1 and mixed['pass_rate'] == 0
    assert mixed['no_verdict_reasons'] == {'provider_error': 1}
    missing = mixed['attempts'][0]
    assert missing['score'] is None and missing['passed'] is None and not missing['truncated']
    assert mixed['gate'] is None and mixed['second_model'] is None
    assert solved['band'] == 'solved' and solved['pass_rate'] == 1
    assert Path('keep.txt').read_text() == 'coin_change\n'


def test_screen_gate_dispatches_second_model_with_its_harness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('deepgym.registry._get_cache_dir', lambda: tmp_path / 'cache')
    calls = []

    def fake_runner(dg, kind, *, allow_model_credentials, host_relay, prices, effort):
        def attempt(env, model, number):
            calls.append((kind, model, number))
            return ScreenAttempt(
                trace_id=model,
                score=0.9 if model == 'second' else 0.0,
                passed=False,
                reason=None if model == 'second' else 'output_limit',
                truncated=model == 'first',
            )

        return attempt

    monkeypatch.setattr('deepgym.screen_runner.make_runner', fake_runner)
    monkeypatch.setattr(
        sys,
        'argv',
        [
            'deepgym',
            'screen',
            'coin_change',
            '--model',
            'first',
            '--gate',
            '--second-model',
            'second',
            '--second-agent',
            'anthropic-completion',
            '--mode',
            'local',
            '--allow-local-exec',
        ],
    )
    main()
    header, row, summary = map(json.loads, Path('screen.jsonl').read_text().splitlines())
    assert set(header) == {
        'type',
        'schema_version',
        'protocol',
        'models',
        'primary_model',
        'provider',
        'attempts_per_model',
        'min_valid',
        'sampling',
        'concurrency',
        'max_spend_usd',
        'prices',
        'deepgym_version',
        'deepgym_commit',
        'dirty_checkout',
        'sandbox_lifetime_s',
        'harbor_settings',
        'tasks',
    }
    assert set(summary) == {
        'type',
        'attempts',
        'cost_usd',
        'known_cost_usd',
        'unknown_cost_attempts',
        'unknown_cost_reasons',
        'not_run',
        'limit_reached_at_usd',
        'policy_failures',
        'truncated',
    }
    assert header['schema_version'] == 4 and header['type'] == 'header'
    assert header['sandbox_lifetime_s'] is None and header['harbor_settings'] == {}
    assert header['sampling'] == {'effort': 'maximum', 'output': 'provider maximum'}
    assert header['models'] == {'first': 'openai-completion', 'second': 'anthropic-completion'}
    assert header['tasks'] == {'coin_change': row['environment_sha256']}
    assert header['protocol'] == 'rule17-screen' and header['attempts_per_model'] == 3
    assert calls == [('openai-completion', 'first', 1), ('anthropic-completion', 'second', 1)]
    stats_keys = {
        'model',
        'attempted',
        'valid',
        'no_verdict',
        'no_verdict_reasons',
        'policy_failures',
        'truncated',
        'solved',
        'pass_rate',
        'pass_rate_ci95',
        'reward_variance',
        'band',
    }
    assert set(row) == stats_keys | {
        'type',
        'task_id',
        'environment_sha256',
        'start_state',
        'min_valid',
        'attempts',
        'not_run',
        'second_model',
        'gate',
    }
    assert set(row['second_model']) == stats_keys
    assert row['gate'] == {'threshold': 0.9, 'decision': 'retired', 'provisional': True}
    assert (
        row['type'] == 'task'
        and row['model'] == 'first'
        and row['second_model']['model'] == 'second'
    )
    first, second = row['attempts']
    for attempt in (first, second):
        assert set(attempt) == {
            'model',
            'number',
            'trace_id',
            'score',
            'passed',
            'reason',
            'served_models',
            'model_identity',
            'effort',
            'cost_usd',
            'unknown_cost_reason',
            'details',
            'checks',
            'checks_passed',
            'failed_checks',
            'truncated',
        }
    assert (first['model'], first['score'], first['passed'], first['truncated']) == (
        'first',
        0.0,
        False,
        True,
    )
    assert first['reason'] == 'output_limit'
    assert row['valid'] == 1 and row['no_verdict'] == 0 and row['no_verdict_reasons'] == {}
    assert second['model'] == 'second' and second['score'] == 0.9 and not second['truncated']
    # The cut-off zero counts in the rate, and every reader can tell it from a wrong answer.
    assert (row['pass_rate'], row['policy_failures'], row['truncated']) == (
        0,
        {'output_limit': 1},
        1,
    )
    assert (row['second_model']['policy_failures'], row['second_model']['truncated']) == ({}, 0)
    assert (summary['policy_failures'], summary['truncated']) == ({'output_limit': 1}, 1)
    assert '\tpolicy_failures=output_limit:1\ttruncated=1' in capsys.readouterr().out


def test_cli_samples_grades_and_writes_a_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path / 'traces'))
    monkeypatch.setattr('deepgym.registry._get_cache_dir', lambda: tmp_path / 'cache')
    answer = load_environment('coin_change').reference_solution
    assert answer
    requests = install(monkeypatch, 'openai', 200, openai_sse(answer))
    monkeypatch.setattr(
        sys,
        'argv',
        [
            'deepgym',
            'screen',
            'coin_change',
            '--mode',
            'local',
            '--allow-local-exec',
            '--model',
            'fake-model',
            '--attempts',
            '1',
        ],
    )
    main()
    header, row, _ = map(json.loads, Path('screen.jsonl').read_text().splitlines())
    assert row['pass_rate'] == 1 and row['band'] == 'solved' and len(requests) == 1
    trace = load_trace(tmp_path / 'traces' / (row['attempts'][0]['trace_id'] + '.jsonl'))
    assert trace.provenance.env.environment_sha256 == header['tasks']['coin_change']
    assert trace.result and trace.result.has_verdict and trace.result.score == 1


@pytest.mark.parametrize(
    ('mode', 'system', 'raised'),
    [
        ('e2b', 'linux', 'started'),
        ('daytona', 'linux', 'started'),
        ('docker', 'linux', 'desktop sessions require --mode daytona or --mode e2b'),
        ('e2b', 'windows', 'desktop sessions require --mode daytona'),
    ],
)
def test_screen_checks_the_desktop_provider_before_it_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, system: str, raised: str
) -> None:
    monkeypatch.chdir(tmp_path)
    snapshot = 'windows' if system == 'windows' else None
    env = ComputerUseEnvironment(task='t', name='desk', os=system, snapshot=snapshot)
    monkeypatch.setattr('deepgym.screen_tasks.resolve_screen_tasks', lambda *a, **k: {'desk': env})
    monkeypatch.setattr('deepgym.DeepGym', lambda mode: None)

    def start(*args: object, **kwargs: object) -> None:
        raise ValueError('started')

    monkeypatch.setattr('deepgym.screen_runner.make_runner', start)
    argv = ['screen', 'desk', '--model', 'm', '--agent', 'anthropic-computer', '--mode', mode]
    args = _build_parser().parse_args([*argv, '--attempts', '1', '--min-valid', '1'])
    with pytest.raises(ValueError, match=f'{raised}$'):
        cli_screen.run(args)


def test_the_summary_adds_up_the_policy_stops_of_every_model_and_task() -> None:
    one_model = {'policy_failures': {'refusal': 1}, 'truncated': 1, 'second_model': None}
    second = {'policy_failures': {'refusal': 2, 'error': 1}, 'truncated': 2}
    gated = {'policy_failures': {}, 'truncated': 0, 'second_model': second}

    assert policy_outcomes([one_model, gated]) == {
        'policy_failures': {'refusal': 3, 'error': 1},
        'truncated': 3,
    }
