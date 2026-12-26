"""A crash over something that only the fix has is no bug of the unfixed code: the case tests how
the fix is written, and the task does not say so. Any other crash is the code's own."""

import json
import time
import traceback
from collections.abc import Callable
from difflib import unified_diff
from pathlib import Path

import pytest

from deepgym.factory.scaffold import KINDS, scaffold
from deepgym.models import CaseResult, RunResult
from deepgym.qa.evidence import error_line
from deepgym.qa.new_names import asks_for, names_of_the_fix, unnamed_names
from deepgym.registry import load_environment_dir
from tests.test_qa_unfixed_crashes import _CONTROLS, _controls, _gate_controls, _gym

_BEFORE = """
from dataclasses import dataclass

@dataclass
class Rate:
    value: float

class Money:
    def __init__(self, text):
        self.text = text.strip()

def parse(text):
    return {'text': Money(text).text}
"""
_AFTER = """
from dataclasses import dataclass

@dataclass
class Rate:
    value: float
    unit: str = 'm'

class Money:
    currency = 'EUR'

    def __init__(self, text):
        self.text = strip(text)
        self.code = 'EUR'

    def euros(self):
        amount = exact(self.text)
        return amount

def strip(text):
    return text.strip()

def exact(text):
    return float(text)

def sum(amounts):
    return exact(amounts[0])

def parse(text, strict=False):
    total = Money(text)
    return {'text': total.text, 'cents': total.euros() * 100}
"""


def _said(error: str, before: str, after: str, task: str, given: str = '') -> str | None:
    """What QA says of a case that ended in *error* on the input *given*, for a fix of amounts.py.
    A driver of the verifier's lies beside the repo's files, and says nothing of them."""
    driver = {'probe.py': 'from amounts import strip\n\ndef probe(text):\n    strip(text)\n'}
    names = unnamed_names(driver | {'amounts.py': before}, driver | {'amounts.py': after}, task)
    cases = [
        CaseResult(id='ok', passed=True, actual_summary='1'),
        CaseResult(id='odd', passed=False, error=error, input_summary=given),
    ]
    run = RunResult(
        score=0.0,
        passed=False,
        output='',
        stderr='',
        exit_code=1,
        execution_time_ms=0.0,
        sandbox_id='',
        error_type='solution_error',
        cases=cases,
    )
    return asks_for(run, names)


@pytest.mark.parametrize(
    ('error', 'name'),
    [
        # The unfixed code calls text.strip(). That defines no strip of its own.
        ("raised AttributeError: solution has no attribute 'strip'", 'strip'),
        ("raised AttributeError: module 'lib.amounts' has no attribute 'exact'", 'exact'),
        ("ImportError: cannot import name 'exact' from 'amounts' (/work/amounts.py)", 'exact'),
        ("raised AttributeError: 'Money' object has no attribute 'euros'", 'euros'),
        ("raised AttributeError: 'Money' object has no attribute 'code'", 'code'),
        ("raised AttributeError: type object 'Money' has no attribute 'currency'", 'currency'),
        ("raised TypeError: parse() got an unexpected keyword argument 'strict'", 'strict'),
        ("raised TypeError: Rate.__init__() got an unexpected keyword argument 'unit'", 'unit'),
        ("raised KeyError: 'cents'", 'cents'),
        # Said of something else, or not for sure: an honest crash, which the line shows.
        ("raised AttributeError: module 'numpy' has no attribute 'exact'", None),
        ("raised AttributeError: 'Order' object has no attribute 'euros'", None),
        ("raised AttributeError: 'NoneType' object has no attribute 'euros'", None),
        ("raised AttributeError: 'Money' object has no attribute 'amount'", None),
        ("raised AttributeError: solution has no attribute 'probe'", None),
        ("raised AttributeError: solution has no attribute 'sum'", None),
        ("raised TypeError: load() got an unexpected keyword argument 'strict'", None),
        ("raised NameError: name 'exact' is not defined", None),
        ("raised KeyError: 'total'", None),
        ("raised ValueError: unknown currency 'cents'", None),
    ],
)
def test_only_an_error_that_says_so_for_sure_asks_for_the_fix(error: str, name: str | None) -> None:
    said = _said(error, _BEFORE, _AFTER, 'Amounts lose a cent: use exact arithmetic.')
    assert (said or '').startswith(f"case 'odd' asks for `{name}`, a name" if name else '')
    assert bool(said) == bool(name)


@pytest.mark.parametrize(
    ('task', 'names_it'),
    [
        ('Put the arithmetic into `exact`.', True),
        ('Write it so that `exact(text)` returns a float.', True),
        ('```python\nvalue = exact(text)\n```', True),
        ('Tests call amounts.exact on each text.', True),
        ('Use exact arithmetic.', False),
        ('Fix `parse` so that it is exact on each text.', False),
        ('Be exact (to the cent).', False),
    ],
)
def test_a_task_names_a_thing_as_code(task: str, names_it: bool) -> None:
    said = _said("AttributeError: solution has no attribute 'exact'", _BEFORE, _AFTER, task)
    assert (said is None) == names_it


def test_the_unfixed_code_in_a_task_names_nothing_new() -> None:
    """It calls text.strip(), and most tasks show it."""
    error = "AttributeError: solution has no attribute 'strip'"
    shown = f'It loses a cent.\n\n```python{_BEFORE}```\n'
    assert _said(error, _BEFORE, _AFTER, shown) is not None
    assert _said(error, _BEFORE, _AFTER, f'{shown}\nAdd `strip`.') is None


def test_a_task_names_a_key_in_quotes() -> None:
    assert _said("KeyError: 'cents'", _BEFORE, _AFTER, 'Return the cents too.') is not None
    assert _said("KeyError: 'cents'", _BEFORE, _AFTER, "Return the amount as 'cents' too.") is None


# Everyday crashes: the unfixed function, the fixed one, and an argument that crashes the first.
_CRASHES = {
    'a number instead of a list': (
        'def f(v):\n    return sum(v)\n',
        'def f(v):\n    return sum([v] if isinstance(v, int) else v)\n',
        5,
    ),
    'a text compared with a number': (
        'def f(v):\n    return v > 5\n',
        'def f(v):\n    return int(v) > 5\n',
        '12',
    ),
    'a text divided by a number': (
        'def f(v):\n    return v / 2\n',
        'def f(v):\n    return int(v) / 2\n',
        '8',
    ),
    'a number joined to a text': (
        'def f(v):\n    return v + "%"\n',
        'def f(v):\n    return str(v) + "%"\n',
        5,
    ),
    'a list as a key': (
        'def f(v):\n    return {row: 1 for row in v}\n',
        'def f(v):\n    return {tuple(row): 1 for row in v}\n',
        [[1], [1]],
    ),
    'the length of a number': (
        'def f(v):\n    return len(v)\n',
        'def f(v):\n    return 1 if isinstance(v, int) else len(v)\n',
        3,
    ),
    'a text instead of a dict': (
        'def f(v):\n    return list(v.items())\n',
        'import json\ndef f(v):\n    v = json.loads(v) if isinstance(v, str) else v\n'
        '    return list(v.items())\n',
        '{"a": 1}',
    ),
    'a text instead of bytes': (
        'import hashlib\ndef f(v):\n    return hashlib.sha256(v).hexdigest()\n',
        'import hashlib\ndef f(v):\n    v = v.encode() if isinstance(v, str) else v\n'
        '    return hashlib.sha256(v).hexdigest()\n',
        'a',
    ),
    'a write to a tuple': (
        'def f(v):\n    v[0] = 9\n    return v\n',
        'def f(v):\n    v = list(v) if isinstance(v, tuple) else v\n    v[0] = 9\n    return v\n',
        (1, 2),
    ),
    'a list instead of a record': (
        'def f(v):\n    return v.get("id")\n',
        'def f(v):\n    v = v[0] if isinstance(v, list) else v\n    return v.get("id")\n',
        [{'id': 1}],
    ),
    'None': (
        'def f(v):\n    return v.upper()\n',
        'def f(v):\n    return "" if v is None else v.upper()\n',
        None,
    ),
    'an empty text': (
        'def f(v):\n    return int(v)\n',
        'def f(v):\n    return int(v) if v else 0\n',
        '',
    ),
    'a word in the data': (
        'def f(v):\n    if v != "m":\n        raise ValueError(f"no unit {v!r}")\n    return 1\n',
        'def f(v):\n    feet = 0.3048\n    return feet if v == "feet" else 1\n',
        'feet',
    ),
    'a missing key': (
        'def f(v):\n    return v["total"]\n',
        'def f(v):\n    total = v.get("total", 0)\n    return total\n',
        {},
    ),
    'an index': (
        'def f(v):\n    return v[0]\n',
        'def f(v):\n    return v[0] if v else None\n',
        [],
    ),
    'a word that a table lacks': (
        'RATES = {"EUR": 1}\ndef f(v):\n    return RATES[v]\n',
        'RATES = {"EUR": 1, "JPY": 160}\ndef f(v):\n    return RATES[v]\n',
        'JPY',
    ),
    'a field that nothing sets': (
        'class Bill:\n    def total(self):\n        return self.tax\n\n'
        'def f(v):\n    return Bill().total()\n',
        'class Bill:\n    tax = 0\n\n    def total(self):\n        return self.tax\n\n'
        'def f(v):\n    return Bill().total()\n',
        1,
    ),
    'an argument that its own function lacks': (
        'def read(v):\n    return v\n\ndef f(v):\n    return read(v, strict=True)\n',
        'def read(v, strict=False):\n    return v\n\ndef f(v):\n    return read(v, strict=True)\n',
        1,
    ),
    'a name that a library dropped': (
        'import collections\ndef f(v):\n    return isinstance(v, collections.Mapping)\n',
        'from collections.abc import Mapping\ndef f(v):\n    return isinstance(v, Mapping)\n',
        {},
    ),
}


@pytest.mark.parametrize('bug', _CRASHES)
def test_an_everyday_crash_is_the_unfixed_codes_own(bug: str) -> None:
    before, after, argument = _CRASHES[bug]
    unfixed: dict[str, Callable[[object], object]] = {}
    exec(before, unfixed)
    with pytest.raises(Exception) as crash:  # noqa: PT011 - the error itself is what is read
        unfixed['f'](argument)
    error = f'raised {crash.type.__name__}: {crash.value}'
    task = 'It crashes on some inputs. Fix it.'
    assert _said(error, before, after, task, repr(argument)) is None


@pytest.mark.parametrize(
    ('error', 'given'),
    [
        ("AttributeError: module 'amounts' has no attribute 'exact'", "('exact', '1.10')"),
        ("AttributeError: 'Money' object has no attribute 'euros'", "('1.10', 'euros')"),
        ("TypeError: parse() got an unexpected keyword argument 'strict'", 'text=1, strict=True'),
    ],
)
def test_a_name_in_the_input_is_the_verifiers_own_choice(error: str, given: str) -> None:
    """A driver that takes the name of a function calls it for the case. No answer sees that."""
    assert 'a name that only the reference has' in (_said(error, _BEFORE, _AFTER, '', given) or '')


def test_a_long_word_in_an_error_costs_no_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """The error is the answer's own text. A search from each letter of the word takes minutes."""
    started = time.perf_counter()
    assert _said('x' * 150_000, _BEFORE, _AFTER, '') is None
    assert time.perf_counter() - started < 5
    monkeypatch.setattr('deepgym.qa.new_names._NOT_THERE', None)
    run = RunResult.model_construct(cases=[CaseResult(passed=False, error="KeyError: 'cents'")])
    assert asks_for(run, set()) is None  # With nothing to look for, no error is read.


def test_a_function_that_another_file_calls_already_has_to_be_named() -> None:
    """The one everyday bug that is taken for a helper of the fix. The file that calls it may be
    the verifier's own, and nothing in a gym tells the two apart."""
    error = "raised AttributeError: module 'amounts' has no attribute 'exact'"
    assert 'asks for `exact`' in (_said(error, _BEFORE, _AFTER, 'It crashes. Fix it.') or '')


def test_the_names_of_a_fix_come_from_a_patch_or_an_episode(tmp_path: Path) -> None:
    gyms = {kind: scaffold('cents', kind, tmp_path / kind) for kind in KINDS}
    helper = '\n\ndef clean(text):\n    return to_cents(text)\n'
    _add(gyms['repo-patch'], '', helper)
    written = gyms['multi-turn'] / 'reference_actions.json'
    actions = json.loads(written.read_text())
    actions[0]['content'] += helper
    written.write_text(json.dumps(actions))
    found = {kind: names_of_the_fix(load_environment_dir(gym)) for kind, gym in gyms.items()}
    clean = {('module', 'amounts', 'clean'), ('module', 'solution', 'clean')}
    assert found['repo-patch'] >= clean and found['multi-turn'] >= clean
    # The answer is a whole program there: nothing says what it was before.
    assert found['function'] == found['script'] == set()


def test_files_that_are_not_python_have_no_names() -> None:
    broken = {'notes.md': 'clean', 'old.py': 'print "Python 2"', 'data.json': '{"clean": 1}'}
    assert unnamed_names({}, broken, '') == set()


# The unfixed to_cents is right on each amount, and the last one asks for something of the fix.
_RIGHT = "round(float(amount.replace(',', '')) * 100)"
_ASKS = """
_run_case, _grade = run_case, verify
def run_case(index, amount, function):
    if ',' in amount:
        patched = load_files(apply_patch(solution_source(answer), fixture()), ENTRY)
        function = lambda text: {}
    return _run_case(index, amount, function)
def verify(solution_path, test_cases_path=None):
    global answer
    answer = solution_path
    return _grade(solution_path, test_cases_path)
"""


def _add(gym: Path, unfixed: str, fixed: str) -> None:
    """End amounts.py with *unfixed*, and let that be all the reference changes, into *fixed*."""
    repo = gym / 'repo/amounts.py'
    start = repo.read_text()
    repo.write_text(start + unfixed)
    lines = (start + unfixed).splitlines(True), (start + fixed).splitlines(True)
    diff = unified_diff(*lines, 'a/amounts.py', 'b/amounts.py')
    (gym / 'reference_solution.diff').write_text(''.join(diff))


@pytest.mark.parametrize(
    ('unfixed', 'fixed', 'call', 'name'),
    [
        ('', '\n\ndef strip(text):\n    return to_cents(text)\n', 'patched.strip(text)', 'strip'),
        (
            '\n\ndef report(text):\n    return {}\n',
            "\n\ndef report(text):\n    return {'cents': to_cents(text)}\n",
            "patched.report(text)['cents']",
            'cents',
        ),
    ],
)
def test_a_gym_that_tests_how_the_fix_is_written_has_to_say_it(
    tmp_path: Path, unfixed: str, fixed: str, call: str, name: str
) -> None:
    """A right fix that calls its helper, or its key, something else would get nothing."""
    gym = _gym(tmp_path, _RIGHT, _ASKS.format(call))
    _add(gym, unfixed, fixed)
    controls = _gate_controls(gym)
    assert controls.status == 'inconclusive'
    for control in _CONTROLS:
        assert f'{control}: 4 of 4 runs not counted' in controls.details
    assert (
        f"the first because case 'case_2' asks for `{name}`, a name that only the reference has. "
        'A right answer may use another: say the name in task.md, in backticks, or test through '
        'what the code had before'
    ) in controls.details


def test_a_task_that_says_the_name_may_ask_for_it(tmp_path: Path) -> None:
    gym = _gym(tmp_path, _RIGHT, _ASKS.format('patched.strip(text)'))
    _add(gym, '', '\n\ndef strip(text):\n    return to_cents(text)\n')
    with (gym / 'task.md').open('a') as task:
        task.write('\nAdd a function `strip` that does the same.\n')
    controls = _gate_controls(gym)
    assert controls.passed, controls.details


_REPORTS_THE_TRACEBACK = """
import traceback
_verify = verify
def verify(solution_path, test_cases_path=None):
    grade = _verify(solution_path, test_cases_path)
    try:
        raise OSError(f'cannot read {__file__}')
    except OSError:
        said = traceback.format_exc()
    for case in grade['cases']:
        if case.get('error_type'):
            case['error'] = said
    return grade
"""


def test_no_path_of_a_traceback_reaches_a_passing_line(tmp_path: Path) -> None:
    """The line goes into approval.json, which people share."""
    controls = _controls(tmp_path, 'round(float(amount) * 100)', _REPORTS_THE_TRACEBACK)
    assert controls.passed and 'verifier.py' not in controls.details, controls.details
    assert "first 'case_2' (OSError: cannot read ...)" in controls.details


def test_a_pass_shows_the_error_it_rests_on(tmp_path: Path) -> None:
    """Whose error it is, the code's or the verifier's own, a report cannot tell. A reader can."""
    controls = _controls(tmp_path, 'round(float(amount) * 100)')
    assert controls.passed, controls.details
    for name in _CONTROLS:
        assert (
            f"{name} scored 0, with an error in 1 of 3 cases, first 'case_2' (raised ValueError: "
            "could not convert string to float: '1,234.50')"
        ) in controls.details


def test_the_error_in_a_report_is_its_last_line_without_paths(tmp_path: Path) -> None:
    """A passing report goes into approval.json, which people share."""
    missing = tmp_path / 'a folder' / 'rates.json'
    try:
        missing.read_text()
    except OSError:
        whole = traceback.format_exc()
    assert str(tmp_path) in whole and str(Path(__file__).parent) in whole
    said = "FileNotFoundError: [Errno 2] No such file or directory: '...'"
    assert error_line(whole) == said
    assert error_line('cannot open ~/rates.json, nor /home/jane/rates.json: gone') == (
        'cannot open ..., nor ...: gone'
    )
    for no_path in ("no / for 'str' and 'int'", "no //: for 'str'", '1/2 of the rows and/or none'):
        assert error_line(no_path) == no_path
