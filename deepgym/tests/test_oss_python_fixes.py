"""Regression gates for the reward that reaches a trainer."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from deepgym import DeepGym, load_environment, solution_runtime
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


@pytest.mark.parametrize('drift', ['remove_id', 'change_reason'])
def test_build_check_rejects_exclusion_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drift: str
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from build_oss_python_fixes import check_generated

    tests = {'graded': {'case_id': 'graded'}, 'skipped': {'excluded': 'upstream knownfailure'}}
    expected = json.dumps({'upstream_suite': {'tests': tests}})
    edited = json.loads(expected)
    tests = edited['upstream_suite']['tests']
    key = 'skipped'
    if drift == 'remove_id':
        del tests[key]
    else:
        tests[key]['excluded'] = 'changed reason'
    path = tmp_path / 'provenance.json'
    path.write_text(json.dumps(edited), encoding='utf-8')
    with pytest.raises(ValueError, match='exclusion IDs or reasons changed') as error:
        check_generated(path, expected)
    assert key in str(error.value)
