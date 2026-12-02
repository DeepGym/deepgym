"""The patch baseline exercises the verifier on the unchanged repo."""

from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.factory.scaffold import scaffold
from deepgym.models import CaseResult, Environment, RunResult
from deepgym.qa.baselines import graded_difference, shortcut_baseline, unchanged_patch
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
    cosmetic = local_dg.run(env, '--- a/runs.py\n+++ b/runs.py\n@@ -0,0 +1 @@\n+# edited\n')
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
    reference.write_text(reference.read_text().replace('runs.py', 'unknown.py'))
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
    assert shortcut_baseline(env, local_dg, None, first) is None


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
