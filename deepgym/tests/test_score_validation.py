"""Invalid scores (NaN, inf, out of range, too large for a float) are never reward: no
verdict before the verifier read the solution, the solution's judged 0 after."""

import math

import pytest

from deepgym import DeepGym
from deepgym.exceptions import InvalidScoreError, NoVerdictError, VerifierError
from deepgym.integrations.dapo import make_dapo_reward_fn, make_dapo_shaped_reward_fn
from deepgym.integrations.trl import make_trl_reward_fn
from deepgym.integrations.verl import make_verl_compute_score
from deepgym.models import Action, CaseResult, Environment, MultiTurnEnvironment, checked_score
from deepgym.sandbox import judge_verdict

INVALID = ['float("nan")', 'float("inf")', 'float("-inf")', '-1', '7.5', '10**400']
MARK = '0123456789abcdef0123456789abcdef'
"""The judge's mark that the verifier read the solution."""


@pytest.fixture(scope='module')
def dg() -> DeepGym:
    return DeepGym(mode='local')


def _body(score_expr: str) -> Environment:
    return Environment(task='t', verifier_code=f'return {score_expr}\n')


def _dict_body(score_expr: str) -> Environment:
    return Environment(
        task='t', verifier_code=f'return {{"score": {score_expr}, "passed": True}}\n'
    )


def _script(score_expr: str, components: str = 'None') -> Environment:
    return Environment(
        task='t',
        verifier_code=(
            'import json\n'
            'if __name__ == "__main__":\n'
            f'    print(json.dumps({{"score": {score_expr}, "passed": True, '
            f'"reward_components": {components}}}))\n'
        ),
    )


@pytest.mark.parametrize('make_env', [_body, _dict_body, _script], ids=['body', 'dict', 'script'])
@pytest.mark.parametrize('score', INVALID)
class TestInvalidScores:
    def test_single_run_raises(self, dg: DeepGym, make_env, score: str) -> None:
        with pytest.raises(InvalidScoreError):
            dg.run(make_env(score), '')

    def test_batch_scores_zero(self, dg: DeepGym, make_env, score: str) -> None:
        results = dg.run_batch(make_env(score), ['', '']).results
        assert [(r.score, r.passed, r.error_type) for r in results] == [
            (0.0, False, 'invalid_score')
        ] * 2

    def test_reward_fns_never_hand_out_the_invalid_score(
        self, dg: DeepGym, make_env, score: str
    ) -> None:
        """An invalid score is no verdict: None for TRL-style callbacks; verl's raise."""
        env = make_env(score)
        assert make_trl_reward_fn(env, dg)(completions=['']) == [None]
        assert make_dapo_reward_fn(env, dg)(completions=['']) == [None]
        with pytest.raises(NoVerdictError, match='invalid_score'):
            make_verl_compute_score(env, dg)('ds', '', '')


@pytest.mark.parametrize('make_env', [_body, _script], ids=['body', 'script'])
def test_float_noise_is_clamped(dg: DeepGym, make_env) -> None:
    result = dg.run(make_env('1.0000000001'), '')
    assert result.score == 1.0


@pytest.mark.parametrize('bad', ['float("nan")', 'float("inf")'])
def test_non_finite_reward_components_void_the_verdict(dg: DeepGym, bad: str) -> None:
    """A valid overall score never vouches for a broken component: no trainable 0."""
    env = _script('1.0', f'{{"good": 0.5, "bad": {bad}}}')
    with pytest.raises(InvalidScoreError):
        dg.run(env, '')
    (result,) = dg.run_batch(env, ['']).results
    assert (result.has_verdict, result.error_type) == (False, 'invalid_score')
    assert make_dapo_shaped_reward_fn(env, dg, component='bad')(completions=['']) == [None]


@pytest.mark.parametrize('score', ['float("nan")', '-1', '7.5'])
def test_invalid_case_scores_void_the_verdict(dg: DeepGym, score: str) -> None:
    case = f'{{"passed": True, "score": {score}}}'
    env = Environment(
        task='t', verifier_code=f'return {{"score": 1.0, "passed": True, "cases": [{case}]}}\n'
    )
    with pytest.raises(InvalidScoreError):
        dg.run(env, '')
    with pytest.raises(InvalidScoreError):
        CaseResult(id='c', passed=True, score=float('nan'))


@pytest.mark.parametrize(
    'value', [math.nan, math.inf, -math.inf, -1, 7.5, 'abc', 10**400, -(10**400)]
)
def test_checked_score_rejects(value: object) -> None:
    with pytest.raises(InvalidScoreError):
        checked_score(value)


@pytest.mark.parametrize(
    'line',
    [
        f'{{"score": 1{"0" * 400}, "passed": true}}',
        '{"score": NaN, "passed": true}',
        '{"score": 7.5, "passed": true}',
        '{"score": 0.0, "passed": false, "error_type": "invalid_score"}',
    ],
    ids=['too_large_for_a_float', 'nan', 'out_of_range', 'reported'],
)
def test_an_invalid_score_is_the_solutions_zero_after_the_read(line: str) -> None:
    """The judge's JSON reader keeps a whole number as it is, so a verdict line can carry
    one no float holds. Like any invalid score, it has no verdict before the verifier read
    the solution, and is the solution's judged 0 after: never a crash of the judge."""
    with pytest.raises(InvalidScoreError):
        judge_verdict(line, '', 0, MARK)
    verdict = judge_verdict(f'{MARK}\n{line}', '', 0, MARK).verifier_result
    assert (verdict.score, verdict.passed, verdict.error_type) == (0.0, False, 'solution_error')


def _score_is_n_over_7(mode: str, n: str) -> Environment:
    """A verifier of *mode* whose score is the number *n* divided by 7."""
    if mode == 'script':
        source = (
            'import json, sys\n'
            'if __name__ == "__main__":\n'
            f'    n = {n}\n'
            '    print(json.dumps({"score": n // 7, "passed": True}))\n'
        )
    else:
        source = f'def verify(solution_path, test_cases_path=None):\n    return {n} // 7\n'
    return Environment(task='t', verifier_code=source, verifier_mode=mode)


@pytest.mark.parametrize('mode', ['script', 'verify_function'])
@pytest.mark.parametrize('reads', [True, False], ids=['after_the_read', 'before'])
def test_a_score_the_solution_made_too_large_is_its_zero(
    dg: DeepGym, mode: str, reads: bool
) -> None:
    """A verifier that turns the solution's answer into its score: an answer of 7 followed
    by 400 zeros makes a score no float holds. A script verifier gives the same judged 0 as
    a verifier function, so the policy can't dodge its 0 by the verifier's shape. A score
    the verifier made on its own, before reading the solution, still has no verdict."""
    path = 'sys.argv[1]' if mode == 'script' else 'solution_path'
    env = _score_is_n_over_7(mode, f'int(open({path}).read())' if reads else '7 * 10**400')
    answer = '7' + '0' * 400

    if not reads:
        with pytest.raises(InvalidScoreError):
            dg.run(env, answer)
        return
    result = dg.run(env, answer)
    assert (result.has_verdict, result.score, result.error_type) == (True, 0.0, 'solution_error')


def test_a_verdict_line_nested_too_deep_to_read_is_no_verdict_line() -> None:
    """Python's JSON reader gives up on deep nesting with a RecursionError (on Python 3.10
    and 3.11 already at 5,000 levels). It is a line the judge cannot read: the solution's 0
    after the read, no verdict before, never a crash of the judge."""
    line = '{"a": ' + '[' * 100_000 + ']' * 100_000 + '}'
    assert judge_verdict(f'{MARK}\n{line}', '', 0, MARK).verifier_result.score == 0.0
    with pytest.raises(VerifierError):
        judge_verdict(line, '', 0, MARK)


def test_checked_score_clamps_noise() -> None:
    assert checked_score(-1e-9) == 0.0
    assert checked_score(1.0000000001) == 1.0
    assert checked_score(0.25) == 0.25


@pytest.mark.parametrize('printed', ['nan', 'inf', '-1', '7.5'])
def test_session_step_verifier_rejects_invalid(dg: DeepGym, printed: str) -> None:
    env = MultiTurnEnvironment(
        task='t', max_steps=3, step_verifier_code=f'print(float("{printed}"))'
    )
    with dg.session(env) as session:
        session.start()
        with pytest.raises(VerifierError):
            session.step(Action(content='print(1)'))
        assert session.done
