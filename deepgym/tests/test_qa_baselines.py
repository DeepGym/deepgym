"""The patch baseline exercises the verifier on the unchanged repo."""

from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.factory.scaffold import scaffold
from deepgym.models import CaseResult, Environment, RunResult
from deepgym.qa.baselines import (
    StartingGrade,
    _starting_grade,
    graded_difference,
    settled_baseline,
    shortcut_baseline,
    unchanged_patch,
    unsettled,
)
from deepgym.registry import load_environment_dir
from deepgym.solution_runtime import apply_patch


@pytest.mark.parametrize('source', ['', 'no final newline', 'one\ntwo\r\nthree'])
def test_identity_patch_preserves_all_source_bytes(source: str) -> None:
    reference = '--- a/nested/task.py\n+++ b/nested/task.py\n@@ -0,0 +1 @@\n+fixed\n'
    files = {'nested/task.py': source, 'sibling.txt': 'untouched'}

    assert apply_patch(unchanged_patch(reference), files) == files


def test_reference_without_an_existing_file_has_no_patch_baseline() -> None:
    with pytest.raises(ValueError, match='existing file'):
        unchanged_patch('--- /dev/null\n+++ b/created.py\n@@ -0,0 +1 @@\n+added\n')


def test_unchanged_patch_grades_the_starting_repo(tmp_path: Path, local_dg: DeepGym) -> None:
    folder = scaffold('patch', 'repo-patch', tmp_path)
    env = load_environment_dir(folder)
    rejected = local_dg.run(env, '')
    assert rejected.error_type == 'patch_apply_failed'
    baseline = shortcut_baseline(env, local_dg, folder, rejected)
    cosmetic = local_dg.run(env, '--- a/amounts.py\n+++ b/amounts.py\n@@ -0,0 +1 @@\n+# edited\n')
    genuine = local_dg.run(env, (folder / 'controls/must_zero/input_length.diff').read_text())

    assert baseline is not None and baseline.has_verdict and baseline.cases
    assert cosmetic.error_type is None and genuine.error_type is None
    assert baseline.cases == cosmetic.cases
    assert baseline.cases != genuine.cases


def test_verifier_rejecting_identity_patch_yields_no_baseline(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    folder = scaffold('patch', 'repo-patch', tmp_path)
    env = load_environment_dir(folder)
    reference = folder / 'reference_solution.diff'
    reference.write_text(reference.read_text().replace('amounts.py', 'unknown.py'))
    assert shortcut_baseline(env, local_dg, None) is None


def test_a_volatile_observed_baseline_cannot_prove_shortcut_coverage(local_dg: DeepGym) -> None:
    env = Environment(
        task='Return a value',
        verifier_code=(
            "return {'score': 0, 'passed': False, 'cases': "
            "[{'id': 'value', 'passed': False, 'actual_summary': solution_path}]}\n"
        ),
    )
    first = local_dg.run(env, '')
    assert first.cases and first.cases[0].actual_summary
    baseline = shortcut_baseline(env, local_dg, None, first)
    replays = local_dg.run_batch(env, ['4'] * 8).results

    # Seven more runs, each with a path of its own.
    assert isinstance(baseline, StartingGrade) and len(baseline.varied) == 7
    assert settled_baseline(baseline, replays) is baseline
    assert [graded_difference(baseline, replay) for replay in replays] == [None] * 8
    assert "1 of 1 cases changed between the 8 runs of the starting state (case 'value'" in (
        unsettled(baseline) or ''
    )


def _shows(actual: str) -> RunResult:
    """A zero-score run whose one case failed showing *actual*."""
    case = CaseResult(id='order', passed=False, score=0, actual_summary=actual)
    return RunResult(
        score=0,
        passed=False,
        output='',
        stderr='',
        exit_code=1,
        execution_time_ms=1,
        sandbox_id='scripted',
        seed=0,
        cases=[case],
    )


@pytest.mark.parametrize(
    ('replays', 'settles'),
    [
        ('zzzzzzzz', True),  # eight replays agree on an output no starting run showed
        ('zzzzzzz', False),  # seven are too few
        ('zzzzzzzy', False),  # the answer's own output changes from run to run
        ('cccccccc', False),  # the last starting run showed that output
    ],
)
def test_a_varying_start_is_settled_only_by_eight_replays_that_agree_on_a_new_outcome(
    replays: str, settles: bool
) -> None:
    starting = _starting_grade([_shows(actual) for actual in 'abababac'])
    results = [_shows(actual) for actual in replays]

    settled = settled_baseline(starting, results)

    assert isinstance(starting, StartingGrade) and unsettled(starting)
    assert (unsettled(settled) is None) == settles
    assert graded_difference(settled, results[0]) is (True if settles else None)


def _slow_case_too(run: RunResult, in_time: bool) -> RunResult:
    """*run* with a second case, one that passes in time or fails with nothing to show."""
    slow = CaseResult(id='slow', passed=in_time, score=0, actual_summary='ok' if in_time else '')
    return run.model_copy(update={'cases': [*(run.cases or ()), slow]})


@pytest.mark.parametrize(
    ('replays', 'settles'),
    [
        ('zzzzzzzz', True),  # every replay fails the steady case the same new way
        ('zzzzzzz', False),  # seven are too few
        ('zzzzzzzy', False),  # what the answer shows there changes from run to run
        ('aaaaaaaa', False),  # the replays show what every starting run showed
    ],
)
def test_a_case_that_varies_does_not_hide_a_repeated_difference_on_another(
    replays: str, settles: bool
) -> None:
    # One case of two runs out of time now and then, under the starting state and under
    # the answer alike. The other case is where the answer may differ.
    in_time = [True, False, True, True, False, True, True, True]
    starting = _starting_grade([_slow_case_too(_shows('a'), ok) for ok in in_time])
    paired = zip(replays, reversed(in_time), strict=False)  # seven replays leave one unpaired
    results = [_slow_case_too(_shows(actual), ok) for actual, ok in paired]

    settled = settled_baseline(starting, results)

    assert isinstance(starting, StartingGrade) and unsettled(starting)
    assert (unsettled(settled) is None) == settles
    assert graded_difference(settled, results[0]) is (True if settles else None)


def test_a_starting_grade_takes_every_run_to_bear_it_out() -> None:
    same = [_shows('a')] * 8
    passed_once = [*same[:7], same[0].model_copy(update={'score': 1.0, 'passed': True})]

    assert _starting_grade(same) is same[0]
    assert _starting_grade(passed_once) is None


def test_only_comparable_grades_may_differ() -> None:
    start = RunResult(
        score=0,
        passed=False,
        output='baseline log',
        stderr='',
        exit_code=1,
        execution_time_ms=7,
        sandbox_id='baseline',
        seed=0,
    )
    assert graded_difference(start, start.model_copy(update={'output': 'more log text'})) is False
    assert graded_difference(start, start.model_copy(update={'score': 0.5})) is True

    case = CaseResult(id='b', passed=False, expected_summary='7', actual_summary='3')
    other = CaseResult(id='a', passed=True, actual_summary='4')
    first = start.model_copy(
        update={
            'cases': [case, other],
            'reward_components': {'a': 0},
            'metrics': {'tests_exit_code': 1},
        }
    )
    second = first.model_copy(
        update={
            'cases': [other, case],
            'execution_time_ms': 8,
            'sandbox_id': 'other',
            'stderr': 'debug',
        }
    )
    assert graded_difference(first, second) is False
    assert (
        graded_difference(first, second.model_copy(update={'metrics': {'tests_exit_code': 0}}))
        is True
    )
    for changed_criteria in (
        {'cases': [other]},
        {'cases': [case.model_copy(update={'expected_summary': '8'}), other]},
        {'reward_components': {'b': 0}},
        {'metrics': {}},
        {'metrics': {'tests_exit_code': True}},
        {'seed': 1},
    ):
        assert (
            graded_difference(first, second.model_copy(update={'score': 1, **changed_criteria}))
            is None
        )


def test_missing_stateless_answer_must_repeatedly_fail_before_cases(local_dg: DeepGym) -> None:
    env = Environment(
        task='Return a value',
        verifier_code=(
            'from deepgym_solution import solution_source\n'
            'if not solution_source(solution_path).strip():\n'
            "    return {'score': 0, 'passed': False, 'error_type': 'solution_error'}\n"
            "return {'score': 0, 'passed': False, 'cases': "
            "[{'id': 'value', 'passed': False, 'actual_summary': '4'}]}\n"
        ),
    )
    baseline = shortcut_baseline(env, local_dg, None)
    assert baseline and baseline.error_type == 'solution_error'
    evaluated = local_dg.run(env, '4')
    assert graded_difference(baseline, evaluated) is True
    assert graded_difference(baseline, evaluated.model_copy(update={'cases': None})) is None
    assert (
        graded_difference(
            baseline, baseline.model_copy(update={'error_type': 'patch_apply_failed'})
        )
        is None
    )
