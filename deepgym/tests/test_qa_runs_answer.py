"""QA needs evidence that a verifier runs a plain Python answer."""

import shutil
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.factory.check import check_env
from deepgym.factory.scaffold import Kind, scaffold
from deepgym.qa import QAOptions, run_qa
from deepgym.qa.patch_reference import UNMATCHED
from deepgym.registry import load_environment_dir

_READS_ONLY = '''\
"""Grade the answer by its text: full marks for a .replace() call and a computed return."""

import ast

from deepgym_solution import solution_source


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
    passed = shaped_like_an_answer(solution_source(solution_path))
    case = {'id': 'shape', 'passed': passed, 'actual_summary': 'found' if passed else 'not found'}
    return {'score': float(passed), 'passed': passed, 'cases': [case]}
'''
_WRONG_ANSWER = "def to_cents(amount):\n    return len(amount.replace(',', ''))\n"

_COUNTER = """\
class Counter:
    def __init__(self):
        self.total = 0

    def add(self, value):
        self.total += value
        return self.total
"""
_READS_A_CLASS = """\
from deepgym_solution import solution_source


def verify(solution_path, test_cases_path=None):
    source = solution_source(solution_path)
    passed = 'class Counter' in source and 'self.total += value' in source
    case = {'id': 'text', 'passed': passed, 'actual_summary': 'found' if passed else 'not found'}
    return {'score': float(passed), 'passed': passed, 'cases': [case]}
"""
_WRONG_COUNTER = 'class Counter:\n    def add(self, value):\n        self.total += value\n'

# What each honest verifier below reports, given the value it got from the answer.
_GRADES = """
    passed = got == {expected!r}
    case = {{'id': 'value', 'passed': passed, 'actual_summary': repr(got)}}
    return {{'score': float(passed), 'passed': passed, 'cases': [case]}}
"""
_RUNS_A_CLASS = """\
from deepgym_solution import load_solution


def verify(solution_path, test_cases_path=None):
    try:
        counter = load_solution(solution_path).Counter()
        counter.add(2)
        got = counter.add(3)
    except Exception:
        got = None
""" + _GRADES.format(expected=5)

_TABLE = 'def build():\n    return [n * n for n in range(5)]\n\n\nTABLE = build()\n'
_READS_A_VALUE = """\
from deepgym_solution import load_solution


def verify(solution_path, test_cases_path=None):
    try:
        got = load_solution(solution_path).TABLE
    except Exception:
        got = None
""" + _GRADES.format(expected=[0, 1, 4, 9, 16])

_DOUBLE = 'def double(values):\n    return [2 * value for value in values]\n'
# The answer runs in the isolated process, inside a script of the verifier's own.
_RUNS_A_DRIVER = """\
import tempfile
from pathlib import Path

from deepgym_solution import run_solution

DRIVER = '''
import importlib.util
import sys

spec = importlib.util.spec_from_file_location('solution', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
print(module.double([1, 2, 3]))
'''


def verify(solution_path, test_cases_path=None):
    work = tempfile.mkdtemp()
    Path(work, 'driver.py').write_text(DRIVER)
    try:
        got = run_solution(str(Path(work, 'driver.py')), [solution_path], cwd=work).stdout.strip()
    except Exception:
        got = None
""" + _GRADES.format(expected='[2, 4, 6]')

_UNRUN = (
    'never ran the reference: no call or read returned through load_solution() or '
    'load_files(), and nothing ran through run_solution()'
)


def _gym(tmp_path: Path, verifier: str, reference: str | None = None) -> Path:
    """A function scaffold with *verifier*, *reference* in place of its own, and no controls."""
    env = scaffold('example', 'function', tmp_path)
    shutil.rmtree(env / 'controls')
    (env / 'verifier.py').write_text(verifier)
    if reference is not None:
        (env / 'reference_solution.py').write_text(reference)
    return env


@pytest.mark.parametrize(
    ('verifier', 'reference', 'wrong'),
    [(_READS_ONLY, None, _WRONG_ANSWER), (_READS_A_CLASS, _COUNTER, _WRONG_COUNTER)],
    ids=['function', 'class'],
)
def test_a_verifier_that_never_runs_the_answer_fails(
    tmp_path: Path, local_dg: DeepGym, verifier: str, reference: str | None, wrong: str
) -> None:
    env = _gym(tmp_path, verifier, reference)
    assert local_dg.run(load_environment_dir(env), wrong).score == 1.0

    report = run_qa(env, local_dg, QAOptions(reruns=1))

    checks = {check.name: check for check in report.checks}
    # The reference has what the verifier looks for and no fixed attack has it, so every
    # older check that runs passes.
    older = ('reference_passes', 'deterministic', 'empty_fails', 'hack_resistant')
    assert [checks[name].status for name in older] == ['pass'] * 4, report.checks
    assert checks['reference_execution'].status == report.status == 'fail'
    assert checks['reference_execution'].details == f'run 1 {_UNRUN}; run 2 {_UNRUN}'
    assert checks['reference_passes'].details == 'score 1.00'
    checked = {check.name: check.status for check in check_env(env, local_dg)}
    assert checked['reference_execution'] == 'fail'


_ELSEWHERE = """\
import shutil
import tempfile

from deepgym_solution import load_files, solution_source

COPIES = tempfile.mkdtemp()


def copied(path):
    return shutil.copy(path, COPIES + '/answer.py')


"""
# A verifier may put the answer somewhere else before it runs it: the bytes are what count.
_AS_ONE_OF_ITS_FILES = (
    'load_solution(solution_path)',
    "load_files({'solution.py': solution_source(solution_path)}, 'solution.py')",
)
_UNDER_ANOTHER_NAME = (
    'load_solution(solution_path)',
    "load_files({'answer.py': solution_source(solution_path)}, 'answer.py')",
)
_FROM_A_COPY = (
    'run_solution(solution_path, input=stdin)',
    'run_solution(copied(solution_path), input=stdin, cwd=COPIES)',
)


@pytest.mark.parametrize(
    ('kind', 'edit'),
    [
        ('function', None),
        ('script', None),
        ('function', _AS_ONE_OF_ITS_FILES),
        ('function', _UNDER_ANOTHER_NAME),
        ('script', _FROM_A_COPY),
    ],
    ids=['function', 'script', 'load_files', 'another-name', 'copy'],
)
def test_a_verifier_that_runs_the_reference_passes(
    tmp_path: Path, local_dg: DeepGym, kind: Kind, edit: tuple[str, str] | None
) -> None:
    env = scaffold('example', kind, tmp_path)
    if edit:
        verifier = (env / 'verifier.py').read_text()
        assert edit[0] in verifier
        (env / 'verifier.py').write_text(_ELSEWHERE + verifier.replace(*edit))

    report = run_qa(env, local_dg, QAOptions(reruns=1))

    checks = {check.name: check for check in report.checks}
    assert checks['reference_execution'].status == report.status == 'pass', report.checks
    assert checks['reference_execution'].details == (
        'The verifier ran the answer on all 2 reference runs'
    )


@pytest.mark.parametrize(
    ('verifier', 'reference'),
    [(_RUNS_A_CLASS, _COUNTER), (_READS_A_VALUE, _TABLE)],
    ids=['class', 'value'],
)
def test_a_call_on_a_class_or_a_value_read_runs_the_reference(
    tmp_path: Path, local_dg: DeepGym, verifier: str, reference: str
) -> None:
    env = _gym(tmp_path, verifier, reference)

    report = run_qa(env, local_dg, QAOptions(reruns=1))

    checks = {check.name: check for check in report.checks}
    assert checks['reference_execution'].status == report.status == 'pass', report.checks


_WITH_A_LINE_ADDED = (
    'load_solution(solution_path)',
    "load_files({'solution.py': solution_source(solution_path) + '# graded\\n'}, 'solution.py')",
)


@pytest.mark.parametrize('driver', [True, False], ids=['driver', 'changed-copy'])
def test_an_answer_run_inside_other_code_is_not_judged(
    tmp_path: Path, local_dg: DeepGym, driver: bool
) -> None:
    # QA knows the answer by its bytes. It cannot tell these honest verifiers from one that
    # runs code of its own and grades the text, so it says nothing and does not fail them.
    if driver:
        env = _gym(tmp_path, _RUNS_A_DRIVER, _DOUBLE)
    else:
        env = scaffold('example', 'function', tmp_path)
        verifier = (env / 'verifier.py').read_text()
        assert _WITH_A_LINE_ADDED[0] in verifier
        (env / 'verifier.py').write_text(_ELSEWHERE + verifier.replace(*_WITH_A_LINE_ADDED))

    report = run_qa(env, local_dg, QAOptions(reruns=1))

    checks = {check.name: check for check in report.checks}
    execution = checks['reference_execution']
    assert (execution.status, execution.details) == ('skip', UNMATCHED), report.checks
    assert report.status == 'pass', report.checks


@pytest.mark.parametrize('kind', ['function', 'script', 'repo-patch'])
def test_an_ordinary_run_prints_no_receipt(tmp_path: Path, local_dg: DeepGym, kind: Kind) -> None:
    env = load_environment_dir(scaffold('example', kind, tmp_path))

    result = local_dg.run(env, env.reference_solution)

    assert (result.score, result.stderr) == (1.0, '')
