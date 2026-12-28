"""Where QA does not decide whether a verifier ran a plain answer, and why."""

import json
import shutil
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.factory.check import check_env
from deepgym.factory.scaffold import scaffold
from deepgym.qa import QAOptions, run_qa
from deepgym.qa.patch_reference import COPIED
from deepgym.registry import load_environment_dir

_STARLARK = 'def my_lib(name):\n    native.cc_library(name = name, srcs = glob(["*.cc"]))\n'
_READS_STARLARK = """\
from deepgym_solution import solution_source


def verify(solution_path, test_cases_path=None):
    passed = 'native.cc_library(' in solution_source(solution_path)
    cases = [{'id': 'all', 'passed': passed, 'error': 'another result'}]
    return {'score': float(passed), 'passed': passed, 'cases': cases}
"""


def test_an_answer_in_another_language_is_not_run_by_qa(tmp_path: Path, local_dg: DeepGym) -> None:
    # Starlark parses as Python, but its verifier cannot run it, so it reads the text.
    env = scaffold('example', 'function', tmp_path)
    shutil.rmtree(env / 'controls')
    (env / 'verifier.py').write_text(_READS_STARLARK)
    (env / 'reference_solution.py').write_text(_STARLARK)
    meta = json.loads((env / 'metadata.json').read_text())
    (env / 'metadata.json').write_text(json.dumps({**meta, 'language': 'starlark'}))

    report = run_qa(env, local_dg, QAOptions(reruns=1))

    statuses = {check.name: check.status for check in report.checks}
    assert 'reference_execution' not in statuses, report.checks
    older = ('reference_passes', 'deterministic', 'empty_fails', 'stub_fails')
    assert [statuses[name] for name in older] == ['pass'] * 4, report.checks


# Grades the answer's text, after it runs its own copy of the reference: oracle.py.
_RUNS_AN_ORACLE = """\
import ast
from pathlib import Path

from deepgym_solution import load_files, solution_source


def shaped_like_an_answer(source):
    try:
        body = ast.parse(source).body
    except SyntaxError:
        return False
    entry = [node for node in body if getattr(node, 'name', None) == 'to_cents']
    nodes = [part for node in entry for part in ast.walk(node)]
    replaces = any(isinstance(node, ast.Attribute) and node.attr == 'replace' for node in nodes)
    returns = [node.value for node in nodes if isinstance(node, ast.Return)]
    return replaces and any(value and not isinstance(value, ast.Constant) for value in returns)


def verify(solution_path, test_cases_path=None):
    oracle = Path(__file__).with_name('oracle.py').read_text()
    load_files({'oracle.py': oracle}, 'oracle.py').to_cents('1.5')
    passed = shaped_like_an_answer(solution_source(solution_path))
    cases = [{'id': 'all', 'passed': passed, 'error': 'another result'}]
    return {'score': float(passed), 'passed': passed, 'cases': cases}
"""
_WRONG = "def to_cents(amount):\n    return len(amount.replace(',', ''))\n"
# Grades what the answer returns against what the copy returns: sound, and QA can't tell.
_COMPARES_WITH_AN_ORACLE = """\
from pathlib import Path

from deepgym_solution import load_files, load_solution


def verify(solution_path, test_cases_path=None):
    source = Path(__file__).with_name('oracle.py').read_text()
    oracle = load_files({'oracle.py': source}, 'oracle.py')
    amount = '1,234.5'
    try:
        passed = load_solution(solution_path).to_cents(amount) == oracle.to_cents(amount)
    except Exception:
        passed = False
    cases = [{'id': 'all', 'passed': passed, 'error': 'another result'}]
    return {'score': float(passed), 'passed': passed, 'cases': cases}
"""


@pytest.mark.parametrize(
    ('verifier', 'wrong_score'),
    [(_RUNS_AN_ORACLE, 1.0), (_COMPARES_WITH_AN_ORACLE, 0.0)],
    ids=['grades-the-text', 'compares-the-results'],
)
def test_a_verifier_that_runs_a_copy_of_the_reference_is_undecided(
    tmp_path: Path, local_dg: DeepGym, verifier: str, wrong_score: float
) -> None:
    env = scaffold('example', 'function', tmp_path)
    shutil.rmtree(env / 'controls')
    (env / 'verifier.py').write_text(verifier)
    shutil.copy(env / 'reference_solution.py', env / 'oracle.py')
    meta = json.loads((env / 'metadata.json').read_text())
    meta['support_files'] = [*meta['support_files'], 'oracle.py']
    (env / 'metadata.json').write_text(json.dumps(meta))
    assert local_dg.run(load_environment_dir(env), _WRONG).score == wrong_score

    report = run_qa(env, local_dg, QAOptions(reruns=1))

    checks = {check.name: check for check in report.checks}
    execution = checks['reference_execution']
    assert (execution.status, execution.details) == ('inconclusive', COPIED), report.checks
    assert report.status == 'inconclusive'
    checked = {check.name: check.status for check in check_env(env, local_dg)}
    assert checked['reference_execution'] == 'inconclusive'
