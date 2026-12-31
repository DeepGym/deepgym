"""What a verifier may give beside a plain score, and what its author reads where that is none."""

from __future__ import annotations

import importlib.util
import json
from typing import Any

import pytest

from deepgym import DeepGym
from deepgym.json_reading import CUT
from deepgym.models import Action, Environment, RunResult, VerifierResult
from deepgym.qa.checks import episode
from deepgym.session_env import SOLUTION_FILE, as_session_env
from deepgym.verifier_template import NO_VALID_VERDICT

RIGHT = 'def add(a, b):\n    return a + b\n'
WRONG = 'def add(a, b):\n    return a - b\n'
HAS_NUMPY = importlib.util.find_spec('numpy') is not None
needs_numpy = pytest.mark.skipif(not HAS_NUMPY, reason='numpy is not installed')

LOADS = """\
import datetime, json, sys
from decimal import Decimal
from fractions import Fraction
from deepgym_solution import load_solution

class Silent:
    def __repr__(self):
        raise ValueError("no words")

class Yes:
    __class__ = property(lambda self: Fraction)

    def __repr__(self):
        return "yes"

    def __float__(self):
        return 1.0

def bare(*kinds):  # a class without a __module__, as type() makes it in an exec
    return eval('type("Bare", kinds, {})', {"kinds": kinds})

answer = load_solution(sys.argv[1])
ok = answer.add(1, 2) == 3
"""
WITH_NUMPY = f'import numpy as np\n{LOADS}'
OLD_NUMPY = f"""{LOADS}
numpy = sys.modules["numpy"] = type(sys)("numpy")
numpy.bool_ = type("bool_", (complex,), {{"__module__": "numpy"}})
"""
CURE = 'return "score" and "passed", with "passed" True only if the answer solves the task'
TWENTY = ', '.join(map(str, range(20)))


def _graded(dg: DeepGym, value: str, answer: str = RIGHT, *, first: str = '') -> RunResult:
    """The result of a verifier that returns *value* after the lines *first*, or after those that
    *value* needs: with numpy, with a stand-in for numpy 1, or with neither."""
    first = first or (WITH_NUMPY if 'np.' in value else OLD_NUMPY if 'numpy.' in value else LOADS)
    return dg.run(Environment(task='Add.', verifier_code=f'{first}return {value}\n'), answer)


def _printed(dg: DeepGym, value: str, answer: str = RIGHT) -> RunResult:
    """The result of a verifier that prints *value*."""
    code = f'{LOADS}if __name__ == "__main__":\n    print(json.dumps({value}))\n'
    return dg.run(Environment(task='Add.', verifier_code=code), answer)


def _with(field: str) -> str:
    return f'{{"score": float(ok), "passed": ok, {field}}}'


@pytest.mark.parametrize(
    ('value', 'right', 'wrong'),
    [
        pytest.param('np.bool_(ok)', 1.0, 0.0, marks=needs_numpy),
        pytest.param('np.float32(0.75 if ok else 0.25)', 0.75, 0.25, marks=needs_numpy),
        pytest.param('np.int64(ok)', 1.0, 0.0, marks=needs_numpy),
        pytest.param('np.longdouble(ok)', 1.0, 0.0, marks=needs_numpy),
        pytest.param('np.where(ok, 1.0, 0.0)', 1.0, 0.0, marks=needs_numpy),
        ('numpy.bool_(ok)', 1.0, 0.0),
        ('Fraction(3 if ok else 1, 4)', 0.75, 0.25),
        ('Decimal("0.75") if ok else Decimal("0.25")', 0.75, 0.25),
        ('{"score": Fraction(3 if ok else 1, 4), "passed": ok}', 0.75, 0.25),
        ('type("Own", (dict,), {"get": {"score": float(ok), "passed": ok}.get})()', 1.0, 0.0),
        ('bare(dict)(score=float(ok), passed=ok)', 1.0, 0.0),
    ],
)
def test_a_number_or_bool_of_another_kind_is_a_score(
    local_dg: DeepGym, value: str, right: float, wrong: float
) -> None:
    results = [_graded(local_dg, value, answer) for answer in (RIGHT, WRONG)]

    assert [(result.score, result.passed) for result in results] == [(right, True), (wrong, False)]
    assert [result.error_type for result in results] == [None, None]


NUMPYS = """{
    "score": np.float32(ok), "passed": np.bool_(ok), "truncated": np.bool_(ok), "seed": np.int64(7),
    "metrics": {
        "mean": np.float32(0.5), "by_class": {np.int64(1): np.arange(2000)}, "none": np.ma.masked,
        "took": np.timedelta64(5, "s"), "table": np.matrix([[1.0, 2.0]]),
    },
    "cases": [{"id": np.int64(3), "passed": np.bool_(ok), "score": np.float32(ok), "at": {ok}}],
}""".replace('\n', ' ')


@needs_numpy
def test_numpys_values_in_a_dict_cost_no_score(local_dg: DeepGym) -> None:
    result = _graded(local_dg, NUMPYS)

    assert (result.score, result.passed, result.truncated, result.seed) == (1.0, True, True, 7)
    assert result.metrics == {
        'mean': 0.5,
        'by_class': {'1': list(range(2000))},
        'none': None,
        'took': '5 seconds',
        'table': [[1.0, 2.0]],
    }
    assert [(case.id, case.passed, case.score) for case in result.cases or []] == [('3', True, 1.0)]


@pytest.mark.parametrize('grade', [_graded, _printed], ids=['returned', 'printed'])
def test_what_is_only_there_to_be_read_may_be_of_any_kind(local_dg: DeepGym, grade: Any) -> None:
    case = (
        '{"id": 1, "passed": ok, "input_summary": [1, 2], "expected_summary": None, '
        '"actual_summary": 3.5, "error": False}'
    )
    more = '{"passed": ok, "error": [7]}, {"passed": ok, "error": ""}'
    value = _with(f'"details": ["1 of 1", {{"left": None}}], "cases": [{case}, {more}]')

    right, wrong = (grade(local_dg, value, answer) for answer in (RIGHT, WRONG))

    assert (right.score, right.passed, wrong.score, wrong.error_type) == (1.0, True, 0.0, None)
    assert right.output == "['1 of 1', {'left': None}]"
    assert right.cases is not None
    assert [case.error for case in right.cases] == [None, '[7]', '']
    assert right.cases[0].model_dump(exclude={'passed', 'score', 'execution_time_ms', 'error'}) == {
        'id': '1',
        'input_summary': '[1, 2]',
        'expected_summary': 'None',
        'actual_summary': '3.5',
    }


@pytest.mark.parametrize(
    ('details', 'said'),
    [
        ('ValueError("7 is odd")', '7 is odd'),
        ('[{3}, datetime.date(2026, 1, 2)]', "['{3}', '2026-01-02']"),
        ('Silent()', 'Silent object at 0x'),
        ('[Silent()]', 'Silent object at 0x'),
        ('bare()()', 'Bare object at 0x'),
        ('{"x" * 1_000_000}', f"{{'{'x' * 1_000_000}'}}"),
    ],
    ids=['an error', 'in a list', 'silent', 'one of them silent', 'of no module', 'a megabyte'],
)
def test_details_that_json_has_no_kind_for_are_kept_as_text(
    local_dg: DeepGym, details: str, said: str
) -> None:
    result = _graded(local_dg, _with(f'"details": {details}'))

    assert (result.score, result.passed) == (1.0, True)
    assert said in result.output


def test_details_nested_too_deep_to_write_out_cost_no_score() -> None:
    deep: list[object] = []
    for _ in range(1_000_000):
        deep = [deep]

    result = VerifierResult.model_validate({'score': 1.0, 'passed': True, 'details': deep})

    assert result.details == CUT


def test_metrics_keep_what_json_has_no_kind_for_as_text(local_dg: DeepGym) -> None:
    metrics = '{"cost": Decimal("12.50"), "seen": {4}, (1, 2): [Fraction(1, 3)], None: 1, 2.5: ok}'
    result = _graded(local_dg, _with(f'"metrics": {metrics}'))

    assert result.score == 1.0
    kept = {'cost': '12.50', 'seen': '{4}', '(1, 2)': ['1/3'], 'null': 1, '2.5': True}
    assert result.metrics == kept


@pytest.mark.parametrize(
    'more',
    ['', ', "details": "all"', ', "cases": [{"id": "a", "passed": ok}], "schema_version": "1.0"'],
)
def test_passed_without_a_score_is_full_marks_or_none(local_dg: DeepGym, more: str) -> None:
    right, wrong = (_graded(local_dg, f'{{"passed": ok{more}}}', a) for a in (RIGHT, WRONG))

    assert [(r.score, r.passed, r.error_type) for r in (right, wrong)] == [
        (1.0, True, None),
        (0.0, False, None),
    ]
    assert right.output == wrong.output == ('all' if 'details' in more else '')


@pytest.mark.parametrize('error', ['solution_error', 'sandbox_error'])
def test_passed_beside_an_error_gives_no_score(local_dg: DeepGym, error: str) -> None:
    result = _graded(local_dg, f'{{"passed": True, "error_type": "{error}"}}')

    assert (result.score, result.output, result.error_type) == (0.0, '', error)


@pytest.mark.parametrize(
    ('value', 'said'),
    [
        ('{"passed": ok, "reward": 0.4}', f'only passed, reward; {CURE}'),
        ('{"passed": ok, "reason": Silent()}', f'only passed, reason; {CURE}'),
        ('{"passed": ok, "reward_components": {"a": 0.4}}', 'only passed, reward_components; '),
        ('{"reward": 1.0}', f'only reward; {CURE}'),
        ('{}', f'it is empty; {CURE}'),
        ('{Silent(): 1}', 'only <'),
        ('dict.fromkeys(range(20))', f'only {TWENTY}; {CURE}'),
        ('dict.fromkeys(range(200_000))', f'only {TWENTY} and 199,980 more; {CURE}'),
        ('{"details": ["my words"]}', 'only details; '),
    ],
)
def test_a_dict_that_leaves_the_score_open_gets_0_and_says_so(
    local_dg: DeepGym, value: str, said: str
) -> None:
    result = _graded(local_dg, value)

    assert (result.score, result.has_verdict, result.error_type) == (0.0, True, None)
    own, _, note = result.output.rpartition('The dict that the verifier returned has no "score", ')
    assert note.startswith(said)
    assert own == ("['my words']\n" if 'details' in value else '')


@pytest.mark.parametrize(
    'value',
    [
        'answer.thing()',
        'Yes()',
        'type("bool_", (Yes,), {"__module__": "numpy"})()',
        'type("bool_", (Yes,), {"__module__": numpy.__name__})()',
        '{"passed": answer.thing()}',
        '{"score": answer.thing(), "passed": ok}',
        '{"score": 1.0, "passed": Yes()}',
        '{"score": 1.0, "passed": True, "cases": [{"passed": Yes()}]}',
        '{"score": None, "passed": True}',
        '{"score": 1.0, "passed": 1}',
        '{"passed": 1}',
        '"1.0"',
        '(1.0, "words")',
        pytest.param('np.array([1.0, 1.0])', marks=needs_numpy),
        pytest.param('np.str_("1.0")', marks=needs_numpy),
        pytest.param('np.timedelta64(1, "s")', marks=needs_numpy),
        pytest.param('{"score": 1.0, "passed": np.int64(1)}', marks=needs_numpy),
    ],
)
def test_what_is_no_number_or_bool_by_its_type_is_no_result(local_dg: DeepGym, value: str) -> None:
    thing = 'class Thing:\n    item = __float__ = __bool__ = lambda self: 1.0\nthing = Thing\n'
    result = _graded(local_dg, value, RIGHT + thing)

    assert (result.score, result.passed, result.error_type) == (0.0, False, 'solution_error')
    assert result.output.startswith(f'{NO_VALID_VERDICT}: ')


@pytest.mark.parametrize('value', ['ok', _with('"metrics": {"seen": {4}}')], ids=['bool', 'dict'])
@pytest.mark.parametrize('other', ['None', 'type(sys)("numpy")', 'MagicMock()', 'Raises()', 'Odd'])
def test_a_verifier_may_have_something_else_for_numpy(
    local_dg: DeepGym, other: str, value: str
) -> None:
    first = (
        f'{LOADS}from unittest.mock import MagicMock\n'
        'class Raises:\n    def __getattr__(self, name): raise ImportError(name)\n'
        'class Odd:\n    ndarray = object\n'
        f'for name in ("numpy", "fractions", "decimal"): sys.modules[name] = {other}\n'
    )
    result = _graded(local_dg, value, first=first)

    assert (result.score, result.passed, result.error_type) == (1.0, True, None)


@needs_numpy
def test_a_verifier_may_teach_json_what_numpys_values_are(local_dg: DeepGym) -> None:
    first = f'{WITH_NUMPY}json.JSONEncoder.default = lambda self, value: value.item()\n'
    value = _with('"metrics": {"at": np.datetime64(7, "ns")}, "of": Silent()')
    result = _graded(local_dg, value.replace('ok,', 'np.bool_(ok),'), first=first)

    assert (result.score, result.passed, result.metrics) == (1.0, True, {'at': 7})


def test_a_part_that_the_report_leaves_out_is_not_read(local_dg: DeepGym) -> None:
    """It can hold itself, or be so large that nothing else gets done in time."""
    first = f'{LOADS}tree = {{"seen": {{4}}}}\ntree["parent"] = tree\n'
    result = _graded(local_dg, _with('"tree": tree, "details": {2}'), first=first)

    assert (result.score, result.passed, result.output) == (1.0, True, '{2}')


def test_a_verifier_may_use_pythons_names_for_its_own_things(local_dg: DeepGym) -> None:
    code = (
        'from re import compile\nstr = list = tuple = getattr = object = vars = None\n'
        'def verify(path):\n    return {"score": 1.0, "passed": True, "details": {2}}\n'
    )
    result = local_dg.run(Environment(task='Add.', verifier_code=code), RIGHT)

    assert (result.score, result.output) == (1.0, '{2}')


def test_a_session_and_its_old_verifier_read_it_the_same_way(local_dg: DeepGym) -> None:
    code = f'{LOADS}return {_with(chr(34) + "details" + chr(34) + ": {2}")}\n'
    env = as_session_env(Environment(task='Add.', verifier_code=code))

    result = episode(
        env, [Action(action_type='write_file', path=SOLUTION_FILE, content=RIGHT)], local_dg
    )

    assert (result.score, result.output) == (1.0, '{2}')


def test_a_printed_verdict_that_is_no_json_says_how_to_print_it(local_dg: DeepGym) -> None:
    code = f'{LOADS}if __name__ == "__main__":\n    print({_with(json.dumps("a") + ": 1")})\n'
    result = local_dg.run(Environment(task='Add.', verifier_code=code), RIGHT)

    assert result.score == 0.0
    assert 'Print it with json.dumps' in result.output
