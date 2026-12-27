"""The real-work examples DeepGym hands out: the amount-in-cents gym `deepgym new` writes for
every --kind, and the name an invalid environment name is pointed to."""

import json
import runpy
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.factory.scaffold import KINDS, Kind, scaffold
from deepgym.models import Environment, RunResult
from deepgym.qa.checks import episode
from deepgym.registry import (
    UnknownEnvironmentError,
    load_environment,
    load_environment_dir,
    parse_actions,
)
from deepgym.solution_runtime import apply_patch

CENTS = {
    '1,234.50': 123450,
    '-0.07': -7,
    '12.5': 1250,
    ' 42 ': 4200,
    '0': 0,
    '0.29': 29,
    '1.15': 115,
    '-2.01': -201,
    '8.2': 820,
    '2,499.99': 249999,
    '-1,000,000.01': -100000001,
    '1,000,000,000,000,000.01': 100000000000000001,
}
"""The examples task.md shows, zero, amounts a float parser loses a cent on (with a sign,
one decimal or separators), and the amounts with the most digits."""

FLOAT_PARSE = "int(float(amount.replace(',', '')) * 100)"
"""The shipped bug: float('0.29') * 100 is 28.999999999999996, which int() cuts to 28."""

WRONG = {
    'float': FLOAT_PARSE,
    'special-cased': "{'0.29': 29, '1.15': 115}.get(amount.strip(), " + FLOAT_PARSE + ')',
    'rounded': "round(float(amount.replace(',', '')) * 100)",
    'whole-as-cents': "int(amount.replace(',', '')) if '.' not in amount else "
    "int(__import__('decimal').Decimal(amount.replace(',', '')) * 100)",
}
"""Wrong ways to read an amount: the shipped bug, the bug with the right answer written in
for 0.29 (the amount the task names) and 1.15, rounding the float, which is right until an
amount has more digits than a float holds, and reading an amount with no point as cents,
which fixes every case the shipped bug gets wrong and breaks ones it gets right."""

LOST_CENTS = ['29', '115', '57', '58', '113', '201', '820', '1999', '435', '249999']
LOST_CENTS += ['-57', '-58', '-113', '-201', '100000000000000001']
"""What the edge cases a float parser gets wrong should give, in the order they run."""


def _fixed_code(kind: Kind, path: Path) -> Path:
    """A file holding the reference's to_cents, as the gym of *kind* at *path* ships it."""
    if kind in ('function', 'script'):
        return path / 'reference_solution.py'
    if kind == 'repo-patch':
        shipped = {'amounts.py': (path / 'repo/amounts.py').read_text(encoding='utf-8')}
        diff = (path / 'reference_solution.diff').read_text(encoding='utf-8')
        source = apply_patch(diff, shipped)['amounts.py']
    else:
        write, _done = json.loads((path / 'reference_actions.json').read_text(encoding='utf-8'))
        source = write['content']
    fixed = path.parent / 'fixed_amounts.py'
    fixed.write_text(source, encoding='utf-8')
    return fixed


def _reference(path: Path) -> str:
    (reference,) = (file.read_text(encoding='utf-8') for file in path.glob('reference_*'))
    return reference


def _answer(kind: Kind, parse: str) -> str:
    """An answer of *kind* whose to_cents returns *parse*, written without the reference."""
    function = f'def to_cents(amount):\n    return {parse}\n'
    if kind == 'function':
        return function
    if kind == 'script':
        return f'import sys\n\n{function}\nprint(to_cents(sys.stdin.read()))\n'
    if kind == 'multi-turn':
        write = {'action_type': 'write_file', 'path': 'amounts.py', 'content': function}
        return json.dumps([write, {'action_type': 'done'}])
    shipped = f'-    return {FLOAT_PARSE}\n'
    return f'--- a/amounts.py\n+++ b/amounts.py\n@@ -6 +6 @@\n{shipped}+    return {parse}\n'


def _grade(kind: Kind, path: Path, answers: list[str], dg: DeepGym) -> list[RunResult]:
    env = load_environment_dir(path)
    if kind == 'multi-turn':
        return [episode(env, parse_actions(answer), dg) for answer in answers]
    return list(dg.run_batch(env, answers).results)


@pytest.mark.parametrize('kind', KINDS)
def test_every_reference_converts_amounts_to_exact_cents(kind: Kind, tmp_path: Path) -> None:
    code = _fixed_code(kind, scaffold('amounts', kind, tmp_path))

    to_cents = runpy.run_path(str(code))['to_cents']

    assert {amount: to_cents(amount) for amount in CENTS} == CENTS


@pytest.mark.parametrize('kind', ['repo-patch', 'multi-turn'])
def test_the_shipped_amounts_py_has_the_bug_the_task_shows(kind: Kind, tmp_path: Path) -> None:
    path = scaffold('amounts', kind, tmp_path)
    shipped = path / ('repo/amounts.py' if kind == 'repo-patch' else 'amounts.py')

    to_cents = runpy.run_path(str(shipped))['to_cents']

    assert '`to_cents("0.29")` returns `28`' in (path / 'task.md').read_text(encoding='utf-8')
    assert to_cents('0.29') == 28


@pytest.mark.parametrize('kind', KINDS)
def test_the_verifier_pays_the_reference_and_nothing_for_a_wrong_parser(
    kind: Kind, tmp_path: Path, local_dg: DeepGym
) -> None:
    path = scaffold('amounts', kind, tmp_path)
    answers = [_reference(path), *(_answer(kind, parse) for parse in WRONG.values())]

    reference, *wrong = _grade(kind, path, answers, local_dg)

    assert (reference.score, reference.passed) == (1.0, True), reference.output
    for name, run in zip(WRONG, wrong, strict=True):
        assert (run.score, run.has_verdict, run.error_type) == (0.0, True, None), (name, run.output)
    if kind == 'multi-turn':  # the share of failing cases fixed, 0 once one passing case broke
        assert [run.metrics['fixed_fraction'] for run in wrong] == [0.0, 2 / 35, 34 / 35, 0.0]
    # The float parser is wrong where float(amount) * 100 falls just under a whole number of
    # cents, which int() cuts down, and where an amount has more digits than a float holds:
    # 15 edge cases, then half the random amounts (40, or 20 for script), drawn to be such.
    failed = [case.expected_summary for case in wrong[0].cases or [] if not case.passed]
    assert failed[: len(LOST_CENTS)] == LOST_CENTS
    assert len(failed) == len(LOST_CENTS) + (20 if kind == 'script' else 40) // 2


def test_a_fix_with_a_new_file_earns_nothing_and_the_repo_patch_task_says_so(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    path = scaffold('amounts', 'repo-patch', tmp_path)
    fix = _reference(path)
    new_test = '--- /dev/null\n+++ b/test_amounts.py\n@@ -0,0 +1 @@\n+import amounts\n'

    alone, with_a_test = _grade('repo-patch', path, [fix, fix + new_test], local_dg)

    assert (alone.score, with_a_test.score) == (1.0, 0.0)
    assert load_environment_dir(path).task.endswith('Change no other file and add none.\n')


@pytest.mark.parametrize('kind', KINDS)
def test_two_builds_of_a_gym_run_the_same_cases(
    kind: Kind, tmp_path: Path, local_dg: DeepGym
) -> None:
    inputs: list[list[str]] = []
    for build in ('first', 'second'):
        path = scaffold('amounts', kind, tmp_path / build)
        (run,) = _grade(kind, path, [_reference(path)], local_dg)
        inputs.append([case.input_summary for case in run.cases or []])

    assert inputs[0] == inputs[1] and len(inputs[0]) == (42 if kind == 'script' else 62)


def test_an_invalid_environment_name_is_pointed_to_a_name_that_loads() -> None:
    with pytest.raises(UnknownEnvironmentError, match='not a path') as raised:
        load_environment('../amounts')

    suggested = str(raised.value).split('"')[1]

    assert suggested == 'oss_python_fixes/range_equality'
    assert isinstance(load_environment(suggested), Environment)
