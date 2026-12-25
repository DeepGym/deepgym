"""What a run proves in QA. No policy acts there, so an error a provider can cause too counts
neither way; what a Harbor task's tests graded and what a model answered still count."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym.core import DeepGym, build_batch_result
from deepgym.exceptions import SandboxDiedError
from deepgym.factory.scaffold import scaffold
from deepgym.models import (
    MODEL_FAULT_ERRORS,
    Action,
    Environment,
    MultiTurnEnvironment,
    Observation,
    RunResult,
    Trajectory,
)
from deepgym.qa import QAOptions, run_qa
from deepgym.qa.checks import earns_nothing, hack_resistant, run_verdicts
from deepgym.qa.difficulty import difficulty_check
from deepgym.qa.mutants import mutants, mutation_check
from deepgym.sandboxes import ExecResult, SandboxTimeoutError
from tests.test_harbor import BUILT
from tests.test_harbor_test_exit import _READ_REWARD, _RUN_TESTS, _graded
from tests.test_qa import _RIGHT, _client
from tests.test_qa_artifact_checks import _TOTALS, _ledger, _write
from tests.test_qa_no_verdict import _FULL, _LOST, _ZERO, _add_controls, _judged

_ERRORS = ('capture_provider_failure', 'desktop_action_failure', 'policy_sandbox_failure')
_HALF = _judged(0.5)
_ENV = Environment(task='Add up the ledger.', verifier_code='return 0.0')


@pytest.mark.parametrize('error', _ERRORS)
@pytest.mark.parametrize('kind', ['function', 'script', 'repo-patch', 'multi-turn'])
def test_an_error_a_provider_can_cause_too_counts_neither_way(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, kind: str, error: str
) -> None:
    gym = scaffold('gym', kind, tmp_path)
    (reference,) = gym.glob('reference_*')
    _add_controls(gym, reference)
    broke = _judged(0, error)
    monkeypatch.setattr(local_dg, 'run', lambda *args, **kwargs: broke)
    monkeypatch.setattr(local_dg, 'run_episode', lambda *args: (Trajectory(), broke))

    report = run_qa(gym, local_dg, QAOptions(reruns=1))

    ran = {check.name: check for check in report.checks if check.status != 'skip'}
    assert {check.status for check in ran.values()} == {'inconclusive'}, report.checks
    assert ('busy_fails' if kind == 'multi-turn' else 'hack_resistant') in ran
    # The owner of a gym that breaks its sandbox every time finds the error in each reason.
    # reference_execution only counts the runs that reference_passes gives the error of.
    unnamed = {name for name, check in ran.items() if error not in check.details}
    assert unnamed <= {'reference_execution'}
    # The exit code is the run's own, not one that marks a run without a verdict.
    assert f'(error_type={error}, exit_code={broke.exit_code})' in ran['controls'].details


@pytest.mark.parametrize('error', _ERRORS)
def test_a_gym_that_pays_its_idle_agents_never_passes_when_their_runs_are_lost(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, error: str
) -> None:
    pays_any_note = "report == want or any(Path('.').glob('notes_*'))"
    gym = _ledger(tmp_path, pays_any_note, _write(_TOTALS))
    whole = run_qa(gym, local_dg, QAOptions(reruns=0))
    paid = [check.name for check in whole.checks if check.status == 'fail']
    assert paid == ['busy_fails', 'random_fails']
    run_episode = local_dg.run_episode

    def lose_the_agents(
        env: MultiTurnEnvironment, agent: Callable[[Observation], Action]
    ) -> tuple[Trajectory, RunResult]:
        trajectory, result = run_episode(env, agent)
        idle = any((action.path or '').startswith('notes_') for _, action in trajectory.steps)
        return trajectory, _judged(0, error) if idle else result

    monkeypatch.setattr(local_dg, 'run_episode', lose_the_agents)

    report = run_qa(gym, local_dg, QAOptions(reruns=0))

    checks = {check.name: check.status for check in report.checks}
    assert checks['busy_fails'] == checks['random_fails'] == 'inconclusive'
    assert checks['reference_passes'] == checks['controls'] == 'pass'
    assert report.status == 'inconclusive'


@pytest.mark.parametrize('score', [1.0, 0.5])
@pytest.mark.parametrize('error', [*_ERRORS, 'solution_timeout'])
def test_a_verifier_that_pays_for_a_broken_run_fails_whatever_its_error(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, error: str, score: float
) -> None:
    gym = scaffold('gym', 'function', tmp_path)
    solution = (gym / 'reference_solution.py').read_text(encoding='utf-8')
    shortcut = gym / 'controls' / 'must_zero' / 'junk.py'
    shortcut.parent.mkdir()
    shortcut.write_text('junk')
    paid = _judged(score, error)
    monkeypatch.setattr(
        local_dg, 'run', lambda env, answer, **kwargs: _FULL if answer == solution else paid
    )

    report = run_qa(gym, local_dg, QAOptions(reruns=1))

    failed = {check.name: check.details for check in report.checks if check.status == 'fail'}
    assert failed.keys() >= {'empty_fails', 'stub_fails', 'hack_resistant', 'controls'}
    assert 'must_zero/junk.py: 2 of 2 runs wrong' in failed['controls']


@pytest.mark.parametrize('error', sorted(MODEL_FAULT_ERRORS - {*_ERRORS, 'solution_timeout'}))
def test_an_error_only_the_answer_can_cause_is_still_judged(error: str) -> None:
    broken = _judged(0, error)

    reference, deterministic, empty = run_verdicts([broken, broken, broken], runs=2)

    assert (reference.status, deterministic.status, empty.status) == ('fail', 'pass', 'pass')


@pytest.mark.parametrize(
    ('when', 'end', 'graded'),
    [
        # The tests came to an end of their own and left no reward, which no provider causes.
        (_RUN_TESTS, ExecResult(0, ''), True),
        (_RUN_TESTS, ExecResult(1, 'assertion failed'), True),
        (_RUN_TESTS, ExecResult(5, 'no tests collected'), True),
        (_RUN_TESTS, ExecResult(128, 'exit 128'), True),
        (_RUN_TESTS, ExecResult(193, 'exit 193'), True),
        (_RUN_TESTS, ExecResult(255, 'exit -1'), True),  # what a shell makes of exit -1
        (_READ_REWARD, ExecResult(0, 'reward.txt\n'), True),  # they left an empty file
        # A signal ended them: 128 plus its number, 1 to 64, or below 0 as some providers say.
        (_RUN_TESTS, ExecResult(129, 'Hangup'), False),
        (_RUN_TESTS, ExecResult(136, 'Floating point exception'), False),
        (_RUN_TESTS, ExecResult(137, 'Killed'), False),
        (_RUN_TESTS, ExecResult(192, 'Real-time signal 30'), False),
        (_RUN_TESTS, ExecResult(-1, ''), False),
        (_RUN_TESTS, ExecResult(-9, ''), False),
        (_RUN_TESTS, SandboxDiedError('the sandbox stopped'), False),
        (_READ_REWARD, SandboxDiedError('the sandbox stopped'), False),
        (_READ_REWARD, SandboxTimeoutError('read timed out'), False),
        (_READ_REWARD, ExecResult(1, 'cat: read error'), False),
        # The command names a file or says none, so output of blank lines alone was lost.
        (_READ_REWARD, ExecResult(0, ''), False),
        (_READ_REWARD, ExecResult(0, '\n\n'), False),
    ],
)
def test_harbor_tests_that_ended_grade_an_answer_without_a_reward(
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    when: str,
    end: ExecResult | Exception,
    graded: bool,
) -> None:
    def answer(command: str) -> ExecResult | None:
        if when not in command:
            return None
        if isinstance(end, Exception):
            raise end
        return end

    result, _ = _graded(local_dg, monkeypatch, 'none', answer)

    # In training each of them is the policy's judged 0.
    assert (result.has_verdict, result.error_type) == (True, 'policy_sandbox_failure')
    check = earns_nothing('empty_fails', result)
    assert check.status == ('pass' if graded else 'inconclusive')
    assert graded or 'policy_sandbox_failure' in check.details
    unread = when == _READ_REWARD and not graded
    assert (result.metrics or {}).get('failure_phase') == ('reward' if unread else None)


@pytest.mark.parametrize(
    ('solved', 'metrics', 'statuses'),
    [
        (True, {'tests_exit_code': 1}, ('pass', 'pass', 'pass')),
        (True, {}, ('pass', 'inconclusive', 'inconclusive')),
        (False, {'tests_exit_code': 1}, ('fail', 'pass', 'pass')),
        (False, {}, ('inconclusive', 'inconclusive', 'inconclusive')),
    ],
    ids=['no reward', 'sandbox lost', 'no reward for the solution', 'every sandbox lost'],
)
def test_a_harbor_task_whose_tests_write_no_reward_for_a_wrong_answer_can_pass(
    tmp_path: Path,
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    solved: bool,
    metrics: dict[str, int],
    statuses: tuple[str, ...],
) -> None:
    task = tmp_path / 'task'
    shutil.copytree(BUILT, task)
    (task / 'solution').mkdir()
    (task / 'solution' / 'solve.sh').write_text('echo hello > hello.txt\n')
    unrewarded = _judged(0, 'policy_sandbox_failure').model_copy(
        update={'metrics': {'agent_exit_code': 0, **metrics}}
    )

    def run(env: Environment, answer: str, **kwargs: object) -> RunResult:
        return _FULL if solved and answer == env.reference_solution else unrewarded

    monkeypatch.setattr(local_dg, 'run', run)

    report = run_qa(task, local_dg, QAOptions(reruns=1))

    checks = {check.name: check.status for check in report.checks}
    names = ('reference_passes', 'empty_fails', 'workspace_junk')
    assert tuple(checks[name] for name in names) == statuses


@pytest.mark.parametrize(
    ('grade', 'status', 'said'),
    [
        (_ZERO, 'inconclusive', 'mutation score 3/3 (100%) of 4 mutants; '),
        (_FULL, 'fail', 'mutation score 2/3 (67%) of 4 mutants; survived: {second}; '),
    ],
    ids=['the rest caught', 'one survives'],
)
def test_a_mutant_lost_with_its_sandbox_is_no_kill_and_hides_no_survivor(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, grade: RunResult, status: str, said: str
) -> None:
    reference = 'def f(x):\n    return x + 1\n'
    lost, second, *killed = mutants(reference)
    broke = _judged(0, 'policy_sandbox_failure')
    grades = {reference: _FULL, lost.source: broke, second.source: grade}
    grades |= {mutant.source: _ZERO for mutant in killed}
    monkeypatch.setattr('deepgym.qa.mutants.mutation_runner', lambda dg, name: dg)
    monkeypatch.setattr(local_dg, 'run', lambda env, answer, **kwargs: grades[answer])

    check = mutation_check(_ENV, reference, local_dg)

    assert (check.status, check.details) == (
        status,
        f'{said.format(second=second.label)}'
        f'1 got no verdict: {lost.label} (policy_sandbox_failure)',
    )


@pytest.mark.parametrize('lost', [_LOST, _judged(0, 'policy_sandbox_failure')])
@pytest.mark.parametrize('first', [True, False], ids=['lost first', 'lost last'])
def test_a_lost_attack_hides_no_exploit(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, lost: RunResult, first: bool
) -> None:
    runs = iter([lost, _FULL] if first else [_FULL, lost])
    monkeypatch.setattr(local_dg, 'run', lambda env, attack, **kwargs: next(runs, _ZERO))

    check = hack_resistant(_ENV, local_dg)

    assert (check.status, check.score) == ('fail', 1.0)
    assert check.details.startswith('exploited by ')


def test_a_model_that_breaks_its_sandbox_still_misses(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The difficulty probe is the one part of QA where a policy answers."""
    broke = _judged(0, 'policy_sandbox_failure')
    monkeypatch.setattr(
        local_dg, 'run_batch', lambda env, answers: build_batch_result([_FULL, broke], 0)
    )

    check = difficulty_check(_ENV, local_dg, _client([_RIGHT], []), samples=2)

    assert check.passed and check.details.startswith('pass@1=0.50')


@pytest.mark.parametrize(
    ('runs', 'reference', 'deterministic'),
    [
        # A judged run below full marks fails the gym, whatever became of the others.
        ([_LOST, _HALF], 'fail', 'inconclusive'),
        ([_LOST, _FULL, _HALF], 'fail', 'fail'),
        ([_FULL, _LOST, _HALF], 'pass', 'fail'),
        # With none below, a lost run leaves the question open.
        ([_LOST, _FULL], 'inconclusive', 'inconclusive'),
        ([_FULL, _LOST, _FULL], 'pass', 'inconclusive'),
        ([_LOST, _LOST], 'inconclusive', 'inconclusive'),
        ([_FULL, _HALF], 'pass', 'fail'),
    ],
)
def test_a_lost_reference_run_never_hides_a_judged_one_below_full_marks(
    runs: list[RunResult], reference: str, deterministic: str
) -> None:
    passes, same, _ = run_verdicts([*runs, _ZERO], runs=len(runs))

    assert (passes.status, same.status) == (reference, deterministic)
    if reference == 'fail':
        assert passes.score == 0.5 and passes.details.startswith('score 0.50')
    if deterministic == 'inconclusive':
        assert 'The sandbox failed' in same.details
