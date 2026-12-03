"""Regression gates for the reward that reaches a trainer."""

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym import DeepGym, Environment, load_environment, solution_runtime
from deepgym.benchmark_ops import load_environments_from_dir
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


def test_score_is_the_hidden_share_unless_a_required_case_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, 'deepgym_solution', solution_runtime)
    folder = environment_dir('oss_python_fixes/split_after')
    assert folder is not None
    spec = importlib.util.spec_from_file_location('grading', folder.parent / 'grading.py')
    assert spec is not None and spec.loader is not None
    grading = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(grading)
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


_DRAWS_AFTER_CASE = """
import random, runpy, sys
sys.path.insert(0, '.')
observe = runpy.run_path('adapter.py')['observe']
states = []
for seed in (1, 2):
    random.seed(seed)
    assert observe(int(sys.argv[1])) == 'passed'
    states.append(random.getstate())
print(states[0] == states[1])
"""


@pytest.mark.parametrize('env', load_suite('oss_python_fixes'), ids=lambda env: env.name)
def test_upstream_tests_draw_the_same_numbers_every_run(env: Environment, tmp_path: Path) -> None:
    # A statistical upstream test fails for some draws (about 1 in 10,000), so its draws
    # must not depend on the grading process or on the cases run before it.
    fixture = json.loads(env.support_files['fixture.json'])
    files = {path: env.support_files[name] for path, name in fixture['source_files'].items()}
    files.update(solution_runtime.apply_patch(env.reference_solution, files))
    files['adapter.py'] = fixture['adapter']
    for path, text in files.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text, encoding='utf-8')
    name = 'SampleTests.test_invariance_under_permutations_unweighted-'
    (case,) = [case for case in fixture['cases'] if case['id'].startswith(name)]
    argv = [sys.executable, '-I', '-c', _DRAWS_AFTER_CASE, str(case['input'])]
    result = subprocess.run(argv, cwd=tmp_path, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == 'True'


def test_load_dependent_upstream_tests_are_left_out_with_a_reason() -> None:
    # Each passes or fails with machine load: a 0.1-0.2 s wall-clock window or a race with
    # a worker thread. Required, they scored a correct answer 0 at random. Each maps to a
    # test of its class that still runs.
    left_out = {
        'CallbackIterTests.test_abort': 'CallbackIterTests.test_partial_consumption',
        'CallbackIterTests.test_exception': 'CallbackIterTests.test_no_result',
        'TimeLimitedTests.test_basic': 'TimeLimitedTests.test_complete',
    }
    for env in load_suite('oss_python_fixes'):
        folder = environment_dir(f'oss_python_fixes/{env.name}')
        assert folder is not None
        provenance = json.loads((folder / 'provenance.json').read_text(encoding='utf-8'))
        graded = {case_id.rsplit('-', 1)[0] for case_id in provenance['case_ids']}
        for test, kept in left_out.items():
            if kept in graded:
                assert test not in graded and provenance['upstream_exclusions'][test]


def test_only_slow_upstream_tests_get_longer_and_two_hangs_still_fit() -> None:
    # The 10 s default failed these tests under CI load. Raising it for every case let two
    # hung calls use up the run and fail the rest unrun, so only they get longer, sized to
    # leave room in the run for two hangs at the default.
    slow = {
        'DiscreteFourierTransformTests.test_roundtrip',
        'TestConcurrentTee.test_concurrent_consumers',
    }
    for env in load_suite('oss_python_fixes'):
        cases = json.loads(env.support_files['fixture.json'])['cases']
        graded = {case['id'].rsplit('-', 1)[0] for case in cases}
        longer = {
            case['id'].rsplit('-', 1)[0]: case['timeout'] for case in cases if 'timeout' in case
        }
        assert longer.keys() == slow & graded, env.name
        assert min(longer.values(), default=env.timeout) > env.case_timeout, env.name
        assert sum(longer.values()) + 2 * env.case_timeout < env.timeout, env.name


def test_build_log_describes_the_shipped_fixtures() -> None:
    scripts = Path(__file__).resolve().parents[1] / 'scripts'
    log = json.loads((scripts / 'oss_python_fixes_build_log.json').read_text(encoding='utf-8'))
    for row in log['results']:
        folder = environment_dir(row['task'])
        assert folder is not None
        fixture = (folder / 'fixture.json').read_bytes()
        assert hashlib.sha256(fixture).hexdigest() == row['fixture_sha256'], row['task']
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
