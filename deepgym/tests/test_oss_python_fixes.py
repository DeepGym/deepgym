"""Regression gates for the reward that reaches a trainer."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from deepgym import DeepGym, Environment, load_environment, solution_runtime
from deepgym.benchmark_ops import load_environments_from_dir
from deepgym.qa.evidence import as_evidence
from deepgym.registry import environment_dir, load_environment_dir, load_suite


def test_prompt_and_grader_share_the_checkout() -> None:
    for env in load_suite('oss_python_fixes'):
        folder = environment_dir(f'oss_python_fixes/{env.name}')
        assert folder is not None
        assert load_environment_dir(folder).task == env.task
        assert load_environments_from_dir(folder)['.'].task == env.task
        fixture = json.loads(env.support_files['fixture.json'])
        task = (folder / 'task.md').read_text(encoding='utf-8')
        assert 'files' not in fixture
        for path, name in fixture['source_files'].items():
            rel = f'repo/{path}.txt'
            source = (folder / rel).read_bytes().decode('utf-8')
            assert env.support_files[name] == source
            assert source not in task
            if path in fixture['editable']:
                assert env.patch_files[path] == source
                assert f'[{path}]({rel})' in task and env.task.count(source) == 1
            else:
                assert rel not in task and source not in env.task
        assert fixture['adapter'] not in env.task


def test_a_repair_that_breaks_passing_cases_scores_zero() -> None:
    env = load_environment('oss_python_fixes/split_after')
    patch = Path(__file__).with_name('fixtures') / 'split_after_partial.diff'
    result = DeepGym(mode='local').run(env, patch.read_text(encoding='utf-8'))
    assert result.has_verdict and not result.passed
    assert result.metrics['fail_to_pass'] == 1.0
    assert result.metrics['required_failed'] >= 3
    assert result.score == 0.0


@pytest.mark.parametrize('env', load_suite('oss_python_fixes'), ids=lambda env: env.name)
def test_a_right_repair_unlike_upstreams_gets_full_marks(
    env: Environment, local_dg: DeepGym
) -> None:
    folder = environment_dir(f'oss_python_fixes/{env.name}')
    assert folder is not None
    repairs = sorted((folder / 'controls/must_pass').iterdir())
    assert repairs

    for repair in repairs:
        result = local_dg.run(env, repair.read_text(encoding='utf-8'))

        assert [case.id for case in result.cases or () if not case.passed] == [], repair.name
        assert result.passed and result.score == 1.0


@pytest.mark.parametrize('named', ['Fraction', 'Decimal'])
def test_a_repair_without_a_type_that_the_report_names_gets_a_part(
    named: str, local_dg: DeepGym
) -> None:
    # The report names ints too. They are in its own example, so without them the score is 0.
    env = load_environment('oss_python_fixes/range_equality')
    right = 'if len_self == 1:\n+            return True'
    assert env.reference_solution is not None and env.reference_solution.count(right) == 1
    without = right.replace('1:', f'1 and type(self._start).__name__ != {named!r}:')

    result = local_dg.run(env, env.reference_solution.replace(right, without))

    assert 0 < result.score < 1 and result.metrics['required_failed'] == 0


def test_a_range_that_does_not_equal_itself_scores_zero(local_dg: DeepGym) -> None:
    env = load_environment('oss_python_fixes/range_equality')
    right = 'if self is other:\n+            return True'
    assert env.reference_solution is not None and env.reference_solution.count(right) == 1

    result = local_dg.run(
        env, env.reference_solution.replace(right, right.replace('True', 'False'))
    )

    # Every other case passes, so without this one the answer would score 1.
    (failed,) = [case.id for case in result.cases or () if not case.passed]
    assert failed.startswith('test_eq-itself-') and result.score == 0.0


def test_permutations_without_end_fail_long_before_the_time_limit(local_dg: DeepGym) -> None:
    env = load_environment('oss_python_fixes/distinct_permutations')
    right, endless = 'return algorithm(items)', 'return cycle(algorithm(items))'
    assert env.reference_solution is not None and env.reference_solution.count(right) == 1

    result = local_dg.run(env, env.reference_solution.replace(right, endless))

    # No case waits out its limit, and none after it is left unrun. Some read ten items only.
    errors = {case.error for case in result.cases or () if not case.passed}
    assert errors == {'RuntimeError: yielded more than 10000 items', 'output differs from upstream'}
    assert result.score == 0.0


def test_a_len_that_never_ends_costs_one_time_limit(local_dg: DeepGym) -> None:
    env = load_environment('oss_python_fixes/inexact_range').model_copy(update={'case_timeout': 3})
    right, endless = 'value = self._start + i', 'value = self._start - i'
    assert env.reference_solution is not None and env.reference_solution.count(right) == 1

    result = local_dg.run(env, env.reference_solution.replace(right, endless))

    first, hung, *rest = result.cases or ()
    assert first.passed  # QA needs one call that returns to see that the patched file ran.
    assert hung.error == 'TimeoutError: solution call exceeded 3.0s'
    assert {case.error for case in rest} == {f'not run after {hung.id}'}
    assert (result.score, result.error_type) == (0.0, 'solution_timeout')
    # A policy's hang stays a 0. For an answer that must pass, QA counts it neither way.
    assert result.has_verdict and not as_evidence(result, must_pass=True).has_verdict


@pytest.fixture
def grading(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The pack's grading module, as a verifier imports it."""
    monkeypatch.setitem(sys.modules, 'deepgym_solution', solution_runtime)
    folder = environment_dir('oss_python_fixes/split_after')
    assert folder is not None
    spec = importlib.util.spec_from_file_location('grading', folder.parent / 'grading.py')
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ('hangs', 'asked', 'score'),
    [
        ('kept', ['shown', 'hidden', 'kept'], 0.0),  # The score is settled.
        ('hidden', ['shown', 'hidden', 'kept', 'other', 'last'], 0.5),
        (None, ['shown', 'hidden', 'kept', 'other', 'last'], 1.0),
    ],
)
def test_only_a_required_case_that_hangs_ends_the_run(
    grading: ModuleType, hangs: str | None, asked: list[str], score: float
) -> None:
    cases = [
        {'id': 'shown', 'fail_to_pass': True, 'required': True},
        {'id': 'hidden', 'fail_to_pass': True},
        {'id': 'kept'},
        {'id': 'other', 'fail_to_pass': True},
        {'id': 'last'},
    ]
    cases = [{**case, 'input': case['id'], 'expected': case['id']} for case in cases]
    seen = []

    def observe(name: str) -> str:
        seen.append(name)
        if name == hangs:
            raise TimeoutError('solution call exceeded 10.0s')
        return name

    result = grading.grade_observations(cases, observe)

    assert (seen, result['score']) == (asked, score)
    assert [row['id'] for row in result['cases']] == [case['id'] for case in cases]
    not_run = [row for row in result['cases'] if row['id'] not in asked]
    assert {row['error'] for row in not_run} <= {'not run after kept'}
    assert not any(row['passed'] for row in not_run)
    late = 'kept ran out of time, so the score is 0. The 2 cases after it were not run.'
    assert (result['details'] == late) == bool(not_run)
    assert (result.get('error_type') == 'solution_timeout') == bool(not_run)


def test_score_is_the_hidden_share_unless_a_required_case_fails(grading: ModuleType) -> None:
    rows = [{'id': 'a', 'passed': True}, {'id': 'b', 'passed': False}, {'id': 'c', 'passed': True}]
    assert grading.score_cases(rows, {'a', 'b'})['score'] == 0.5
    rows[2]['passed'] = False
    assert grading.score_cases(rows, {'a', 'b'})['score'] == 0.0
    # A report example is required but unscored, so answering only it earns nothing.
    cases = [
        {'id': 'shown', 'input': 0, 'expected': 1, 'fail_to_pass': True, 'required': True},
        {'id': 'hidden', 'input': 1, 'expected': 2, 'fail_to_pass': True},
        {'id': 'kept', 'input': 2, 'expected': 3},
    ]
    scores = [
        grading.grade_observations(cases, answers.__getitem__)['score']
        for answers in ([1, 0, 3], [0, 2, 3], [1, 2, 3])
    ]
    assert scores == [0.0, 0.0, 1.0]


def test_build_log_describes_the_shipped_fixtures() -> None:
    scripts = Path(__file__).resolve().parents[1] / 'scripts'
    log = json.loads((scripts / 'oss_python_fixes_build_log.json').read_text(encoding='utf-8'))
    for row in log['results']:
        folder = environment_dir(row['task'])
        assert folder is not None
        fixture = (folder / 'fixture.json').read_bytes()
        assert hashlib.sha256(fixture).hexdigest() == row['fixture_sha256'], row['task']
        task = (folder / 'task.md').read_bytes()
        assert hashlib.sha256(task).hexdigest() == row['task_sha256'], row['task']
        assert len(json.loads(fixture)['cases']) == row['cases'], row['task']


def _provenance(shape: str, reasons: dict[str, str]) -> dict:
    if shape == 'upstream_exclusions':  # more-itertools: only the tests left out
        return {'upstream_exclusions': reasons}
    # markdown2: the whole upstream suite, graded tests included
    tests = {'graded': {'case_id': 'graded'}}
    tests.update({key: {'excluded': reason} for key, reason in reasons.items()})
    return {'upstream_suite': {'tests': tests}}


@pytest.mark.parametrize('shape', ['upstream_suite', 'upstream_exclusions'])
@pytest.mark.parametrize('drift', ['remove_id', 'change_reason'])
def test_build_check_rejects_exclusion_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: str, drift: str
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from build_oss_python_fixes import check_generated

    key = 'skipped'
    expected = json.dumps(_provenance(shape, {key: 'upstream knownfailure'}))
    edited = _provenance(shape, {} if drift == 'remove_id' else {key: 'changed reason'})
    path = tmp_path / 'provenance.json'
    path.write_text(json.dumps(edited), encoding='utf-8')
    with pytest.raises(ValueError, match='exclusion IDs or reasons changed') as error:
        check_generated(path, expected)
    assert key in str(error.value)
