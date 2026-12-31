"""Screen decisions from fake traced attempts, including missing verdicts and gate ordering."""

import json
from pathlib import Path

import pytest

from deepgym.models import Environment, RunResult
from deepgym.screen import NOT_RUN, ScreenAttempt, observed_models, screen_task
from deepgym.traces.schema import TraceMessage, environment_sha256

ENV = Environment(task='Fixture task', verifier_code='return 1.0')


def screen(rewards: list[float | None], **settings: object) -> dict:
    outcomes = iter(rewards)

    def attempt(env: Environment, model: str, number: int) -> ScreenAttempt:
        assert env is ENV
        score = next(outcomes)
        return ScreenAttempt(
            trace_id=f'{model}-{number}',
            score=score,
            passed=score == 1 if score is not None else None,
            reason='provider_error' if score is None else None,
        )

    return screen_task('fixture', ENV, attempt, model='primary', **settings)


def test_masked_attempts_and_fractional_variance() -> None:
    row = screen([1, 0.5, None, 0.5], attempts=4, min_valid=3)
    assert row['environment_sha256'] == environment_sha256(ENV)
    assert row['band'] == 'learnable'
    assert (row['attempted'], row['valid'], row['no_verdict'], row['solved']) == (4, 3, 1, 1)
    assert row['no_verdict_reasons'] == {'provider_error': 1}
    assert (row['policy_failures'], row['truncated']) == ({}, 0)
    assert row['pass_rate'] == pytest.approx(1 / 3)
    assert row['pass_rate_ci95'] == pytest.approx((0.06149, 0.79234), abs=1e-5)
    assert row['reward_variance'] == pytest.approx(1 / 18)
    assert row['attempts'][2]['score'] is row['attempts'][2]['passed'] is None
    assert [a['trace_id'] for a in row['attempts']] == [f'primary-{i}' for i in range(1, 5)]
    assert row['gate'] is None


@pytest.mark.parametrize(
    ('scores', 'band', 'rate', 'variance'),
    [
        ([1.0, 1.0], 'solved', 1.0, 0),
        ([0.0, 0.0], 'out_of_reach', 0.0, 0),
        ([0.2, 0.2], 'flat_partial', 0.0, 0),
        ([0.2, 0.8], 'learnable', 0.0, 0.09),
        ([1.0, None], 'unmeasured', 1.0, 0),
        ([None, None], 'unmeasured', None, None),
    ],
)
def test_band_from_the_valid_rewards(
    scores: list[float | None], band: str, rate: float | None, variance: float | None
) -> None:
    row = screen(scores, attempts=2)
    assert row['band'] == band and row['pass_rate'] == rate
    if variance is None:
        assert row['reward_variance'] is row['pass_rate_ci95'] is None
    else:
        assert row['reward_variance'] == pytest.approx(variance)


def test_default_plan_and_minimum() -> None:
    row = screen([0, None, None, 0.5, 0, 1, 0, 0])
    assert row['attempted'] == 8 and row['valid'] == row['min_valid'] == 6
    assert row['band'] == 'learnable'


@pytest.mark.parametrize(
    ('scores', 'decision', 'sequence'),
    [
        ([0.90], 'retired', ['primary-1']),
        ([None], 'unresolved', ['primary-1']),
        ([0.7, 0.95], 'retired', ['primary-1', 'other-1']),
        ([0.2, 0, 0.89, None], 'unresolved', ['primary-1', 'other-1', 'primary-2', 'other-2']),
        (
            [0.1, 0.8] * 3,
            'below_threshold',
            [f'{m}-{i}' for i in range(1, 4) for m in ('primary', 'other')],
        ),
    ],
)
def test_rule17_rounds_stop_before_next_model(
    scores: list[float | None], decision: str, sequence: list[str]
) -> None:
    row = screen(scores, gate=True, second_model='other')
    assert [a['trace_id'] for a in row['attempts']] == sequence
    assert row['gate'] == {'threshold': 0.9, 'decision': decision, 'provisional': True}
    if decision == 'below_threshold':
        assert row['valid'] == row['second_model']['valid'] == 3
        assert row['reward_variance'] == row['second_model']['reward_variance'] == 0


@pytest.mark.parametrize(
    'settings',
    [
        {'attempts': 0},
        {'attempts': 2, 'min_valid': 3},
        {'second_model': 'other'},
        {'gate': True, 'second_model': 'primary'},
    ],
)
def test_invalid_plan_dispatches_nothing(settings: dict) -> None:
    with pytest.raises(ValueError):
        screen([], **settings)


@pytest.mark.parametrize('stop', ['output_limit', 'refusal', 'safety_check', 'error'])
def test_screen_counts_a_policy_stop_as_zero_and_masks_a_verifier_failure(stop: str) -> None:
    result = RunResult(
        score=0,
        passed=False,
        output='',
        stderr='',
        exit_code=1,
        execution_time_ms=5,
        sandbox_id='fake',
        error_type='solution_error',
    )
    assert ScreenAttempt.from_result(result, 't').score == 0.0
    broken = result.model_copy(update={'error_type': 'sandbox_error', 'exit_code': 2})
    assert ScreenAttempt.from_result(broken, 't').reason == 'sandbox_error'
    assert ScreenAttempt.from_result(None, 't').reason == 'no_result'
    cutoff = result.model_copy(update={'truncated': True})
    cut = ScreenAttempt.from_result(cutoff, 't')
    assert cut.score == 0 and cut.truncated
    solved = result.model_copy(
        update={'score': 1.0, 'passed': True, 'error_type': None, 'exit_code': 0}
    )
    key = 'sk-proj-' + 'A1b2C3d4E5' * 4
    observations = [
        ScreenAttempt.from_result(solved, 'solved'),
        ScreenAttempt.from_result(solved, 'policy', termination_reason=stop, error=f'No: {key}'),
        ScreenAttempt.from_result(broken, 'infra', termination_reason=stop),
    ]
    row = screen_task(
        'example',
        ENV,
        lambda _env, _model, i: observations[i - 1],
        model='fake',
        attempts=3,
        min_valid=2,
    )
    assert row['valid'] == 2 and row['no_verdict'] == 1 and row['band'] == 'learnable'
    assert row['pass_rate'] == 0.5 and row['reward_variance'] == 0.25
    assert row['no_verdict_reasons'] == {'sandbox_error': 1}
    assert [attempt['details'] for attempt in row['attempts'][:2]] == [None, 'No: [REDACTED]']
    # The zero stays in the rate; the reason says it was a policy stop, not a wrong answer.
    assert row['policy_failures'] == {stop: 1}
    assert row['truncated'] == (2 if stop == 'output_limit' else 0)  # with or without a verdict
    _, policy, infra = row['attempts']
    assert policy['score'] == 0.0 and policy['passed'] is False and policy['reason'] == stop
    assert policy['truncated'] is (stop == 'output_limit')
    assert infra['score'] is None and infra['reason'] == 'sandbox_error'
    with pytest.raises(ValueError):
        ScreenAttempt(trace_id='t', score=0, passed=False, reason='no_verdict')


def low(model: str, number: int) -> ScreenAttempt:
    """An attempt that scored 0.2."""
    return ScreenAttempt(trace_id=f'{model}-{number}', score=0.2, passed=False)


def test_an_attempt_that_did_not_start_is_listed_and_left_out_of_the_counts() -> None:
    def attempt(env: Environment, model: str, number: int) -> ScreenAttempt | None:
        return low(model, number) if number <= 2 else None

    row = screen_task('fixture', ENV, attempt, model='m', attempts=4)

    assert row['not_run'] == [
        {'model': 'm', 'number': 3, 'reason': 'not run (spend limit)'},
        {'model': 'm', 'number': 4, 'reason': 'not run (spend limit)'},
    ]
    assert [entry['trace_id'] for entry in row['attempts']] == ['m-1', 'm-2']
    assert (row['attempted'], row['valid'], row['no_verdict']) == (2, 2, 0)
    assert row['band'] == 'unmeasured'  # four verdicts were asked for


def test_a_gated_task_is_unresolved_at_an_attempt_that_did_not_start() -> None:
    def attempt(env: Environment, model: str, number: int) -> ScreenAttempt | None:
        return low(model, number) if model == 'first' else None

    row = screen_task('fixture', ENV, attempt, model='first', second_model='second', gate=True)

    assert [entry['trace_id'] for entry in row['attempts']] == ['first-1']  # and it stops there
    assert row['gate']['decision'] == 'unresolved'
    assert row['not_run'] == [{'model': 'second', 'number': 1, 'reason': NOT_RUN}]
    assert row['second_model']['attempted'] == 0


def test_duplicate_trace_is_never_counted_twice() -> None:
    def repeated(env: Environment, model: str, number: int) -> ScreenAttempt:
        return ScreenAttempt(trace_id='same', score=0, passed=False)

    with pytest.raises(ValueError, match='duplicate trace ID'):
        screen_task('fixture', ENV, repeated, model='fake')


def test_screen_keeps_one_task_revision_across_attempts(tmp_path: Path) -> None:
    path = tmp_path / 'verifier.py'
    path.write_text('return 1.0', encoding='utf-8')
    env = Environment(task='Fixture', verifier_path=path)
    original = environment_sha256(env)
    calls = []

    def change(task: Environment, model: str, number: int) -> ScreenAttempt:
        calls.append(number)
        path.write_text('return 0.0', encoding='utf-8')
        return ScreenAttempt(trace_id=str(number), score=1, passed=True)

    for _ in range(2):
        with pytest.raises(ValueError, match='task changed'):
            screen_task('fixture', env, change, model='test', expected_sha256=original)
    assert calls == [1]  # drift during the first run and before dispatch of the second


def test_served_models_come_only_from_provider_envelopes() -> None:
    fake = {'model': 'spoofed'}
    messages = [
        TraceMessage(role='tool', content=json.dumps(fake)),
        TraceMessage(
            role='assistant',
            content=json.dumps({'object': 'response', 'output': [fake], 'model': 'real'}),
        ),
        TraceMessage(
            role='assistant', content=json.dumps({'object': 'response', 'output': [fake]})
        ),
        TraceMessage(role='assistant', content=json.dumps(fake)),
        TraceMessage(role='assistant', content='model is spoofed'),
    ]
    assert observed_models('openai-tool', messages=messages) == ('real', None, None, None)
    assert observed_models('openai-completion', response={'output': [fake]}) == (None,)
    assert observed_models('codex') == ()


@pytest.mark.parametrize(
    ('requested', 'resolved', 'observed', 'identity', 'valid'),
    [
        ('model-x', None, (), 'unreported', True),
        ('alias', None, ('other-id',), 'unverified_alias', True),
        ('model-x', None, ('model-x', None), 'partially_reported', True),
        ('model-x', None, ('model-x', 'model-x-2026-05-01'), 'resolved_alias', True),
        ('alias', 'model-20260501', ('model-20260501',), 'matched', True),
        ('alias', 'model-20260501', ('model-20260503',), 'mismatch', False),
        ('model-2026-05-01', None, ('model-2026-05-03',), 'mismatch', False),
        ('alias', None, ('a', 'b'), 'changed', False),
    ],
)
def test_proven_model_identity_conflicts_mask_a_verdict(
    requested: str,
    resolved: str | None,
    observed: tuple[str | None, ...],
    identity: str,
    valid: bool,
) -> None:
    result = RunResult(
        score=1,
        passed=True,
        output='',
        stderr='',
        exit_code=0,
        execution_time_ms=0,
        sandbox_id='fake',
    )
    row = ScreenAttempt.from_result(
        result, 'trace', requested_model=requested, resolved_model=resolved, served_models=observed
    )
    assert row.model_identity == identity
    assert row.served_models == observed
    assert (row.score == 1) is valid
    assert (row.reason is None) is valid


@pytest.mark.parametrize(
    ('second_model', 'revisions', 'reason'),
    [
        (None, ['x-2026-05-01', 'x-2026-05-02'], 'model_changed'),
        ('other', ['x-20260501', 'x-20260501'], 'duplicate_gate_model'),
    ],
)
def test_gate_stops_if_reported_snapshots_drift_or_repeat_across_models(
    second_model: str | None,
    revisions: list[str],
    reason: str,
) -> None:
    snapshots = iter(revisions)

    def run(env: Environment, model: str, number: int) -> ScreenAttempt:
        return ScreenAttempt(
            trace_id=f'{model}-{number}', score=0.1, passed=False, served_models=(next(snapshots),)
        )

    row = screen_task('fixture', ENV, run, model='alias', second_model=second_model, gate=True)
    assert row['gate']['decision'] == 'unresolved'
    assert row['attempts'][-1]['reason'] == reason
    assert row['attempts'][-1]['score'] is None
