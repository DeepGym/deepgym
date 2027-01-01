"""A gym built from a fix ships the code before it, and a grader that pays that code fails."""

import subprocess
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym.core import DeepGym
from deepgym.factory.builder import build
from deepgym.factory.builder_gate import MISSING_OLD_CODE, gate_build
from deepgym.factory.builder_preview import preview_channel
from deepgym.factory.scaffold import Kind, scaffold
from deepgym.models import Environment
from deepgym.qa import run_qa
from deepgym.qa.old_code import BEFORE_FIX, old_code_check
from deepgym.qa.report import QACheck
from deepgym.qa.single_turn import single_turn_checks_with_results
from deepgym.qa.unchanged import UNCHANGED_CHECK
from deepgym.registry import load_environment_dir
from tests import test_builder
from tests.build_records import a_report
from tests.test_builder import _install
from tests.test_builder_commands import _launch
from tests.test_qa_mutants import needs_sandbox

source = test_builder.source  # The same fixture, bound here so pytest finds it by name.
pytestmark = needs_sandbox

# The scaffold's task as a fix: before it, the amount went through a float and lost a cent.
_BEFORE = 'def in_cents(amount):\n    return int(float(amount.replace(",", "")) * 100)\n'
_CRASHED = 'def in_cents(amount):\n    return round(float(amount) * 100)\n'  # On "1,234.50".
_NEW = '# The fix added in_cents (#12):\n#\n# there was \x1b[2Jnone before.\n'
_DATA = '"""The source is a table: no code was fixed."""\n'


def _gym(tmp_path: Path, before: str | None, grader: str = '') -> tuple[Path, Path]:
    """A function gym with a source note, a shortcut and none of the agent's own regressions,
    which can be missing or name other bugs. The lines *grader* change its verifier."""
    gym = scaffold('cents', 'function', tmp_path / 'envs')
    for control in (gym / 'controls' / 'must_fail').iterdir():
        control.unlink()
    for file in filter(Path.is_file, gym.rglob('*')):
        # A name of its own: the builder has the old code of the scaffold's own task.
        file.write_text(file.read_text().replace('to_cents', 'in_cents'))
    (gym / 'controls' / 'must_zero').mkdir()
    shortcut = gym / 'controls' / 'must_zero' / 'length.py'
    shortcut.write_text('def in_cents(amount):\n    return len(amount)\n')
    if before is not None:
        (gym / BEFORE_FIX).write_text(before)
    with (gym / 'verifier.py').open('a') as verifier:
        verifier.write(grader)
    note = tmp_path / 'SOURCE.md'
    note.write_text('A fix of the lost cent and its parent revision.')
    return gym, note


def _gate(gym: Path, note: Path, *, fix: bool = True) -> tuple[str, dict[str, QACheck]]:
    report = gate_build(gym, 'local', note, fix=fix)
    return report.status, {check.name: check for check in report.checks}


def _qa(gym: Path) -> tuple[str, dict[str, QACheck]]:
    """What `deepgym qa` says of the same folder: the gate's last line names that command."""
    report = run_qa(gym, DeepGym(mode='local'))
    return report.status, {check.name: check for check in report.checks}


_GRADES = """
_grade = verify
def verify(solution_path, test_cases_path=None):
    grade = _grade(solution_path, test_cases_path)
    {}
    return grade
"""


def test_a_grader_that_pays_the_code_before_the_fix_in_full_fails(tmp_path: Path) -> None:
    pays = (
        "if 'float(amount' in open(solution_path).read():\n"
        "        for case in grade['cases']:\n            case['passed'] = True\n"
        '        grade.update(score=1.0, passed=True, error_type=None)'
    )
    status, checks = _gate(*_gym(tmp_path, _BEFORE, _GRADES.format(pays)))
    assert status == 'fail'
    assert f'must_fail/{BEFORE_FIX.name}: 4 of 4 runs wrong' in checks['controls'].details


def test_a_grader_that_pays_it_a_share_fails_too(tmp_path: Path) -> None:
    """The old code passes each case the bug did not touch. As a must_fail control it is where
    it should be, below full marks, but it has done nothing toward the task."""
    pays = (
        "share = grade['metrics']['pass_fraction']\n"
        "    grade['score'] = share if share > 0.2 else 0.0"
    )
    gym, note = _gym(tmp_path, _BEFORE, _GRADES.format(pays))
    for status, checks in (_gate(gym, note), _qa(gym)):  # The next command must say so too.
        assert status == 'fail' and checks[UNCHANGED_CHECK].status == 'fail'
        assert 'earned reward without doing the task' in checks[UNCHANGED_CHECK].details


_NEVER_RAN = {
    'a module of its package': ('from .rounding import HALF_UP\n' + _BEFORE, 'ImportError: '),
    'a module that is not there': ('import ledger_rounds\n' + _BEFORE, 'ModuleNotFoundError: '),
    'half a file': (_BEFORE + 'def cents_in(\n', 'SyntaxError: '),
    'its old name': (_BEFORE.replace('in_cents', 'cents'), 'named in_cents'),
    'a method without its class': (_BEFORE.replace('(amount)', '(self, amount)', 1), 'TypeError: '),
    'a bug in every case': ('def in_cents(amount):\n    raise OSError(amount)\n', 'OSError: '),
}


_REPORTS = {
    # The scaffold names a type for what broke the answer, and the error of each case.
    'as the scaffold': 'pass',
    'a plain zero': 'grade.update(error_type=None)',
    'a bare score': 'grade.update(error_type=None, cases=[])',
    'no output': "for case in grade['cases']: case.update(actual_summary='', error=None)",
    'the error as the output': (
        "for case in grade['cases']: case.update(actual_summary=case.get('error') or '0')"
    ),
}
"""Ways for a verifier to report what an answer did."""


def test_a_grader_that_would_pay_the_old_code_does_not_pass_with_one_that_never_ran(
    tmp_path: Path,
) -> None:
    """It pays the share of the cases that the code passes, and an answer that does not load
    gets a plain 0, as in most of DeepGym's own gyms."""
    grader = _GRADES.format(
        "share = grade['metrics']['pass_fraction'] if grade['cases'] else 0.0\n"
        '    grade.update(score=share if share > 0.2 else 0.0, error_type=None)'
    )
    gym, note = _gym(tmp_path, 'from .rounding import HALF_UP\n' + _BEFORE, grader)
    for status, checks in (_gate(gym, note), _qa(gym)):
        assert status == 'inconclusive' and 'ImportError: ' in checks[UNCHANGED_CHECK].reason
    (gym / BEFORE_FIX).write_text(_BEFORE)
    assert _qa(gym)[1][UNCHANGED_CHECK].status == 'fail'


def _graded(gym: Path, grader: str) -> QACheck:
    """The check alone, on a gym whose verifier ends with the line *grader*."""
    with (gym / 'verifier.py').open('a') as verifier:
        verifier.write(_GRADES.format(grader))
    env, dg = load_environment_dir(gym), DeepGym(mode='local')
    checks, results = single_turn_checks_with_results(env, env.reference_solution, dg, 0)
    witnessed = {check.name: check.passed for check in checks}.get('reference_execution', False)
    return old_code_check(env, gym, dg, 1, results[0], results[1], witnessed)


@pytest.mark.parametrize('grader', _REPORTS.values(), ids=_REPORTS)
@pytest.mark.parametrize(('before', 'error'), _NEVER_RAN.values(), ids=_NEVER_RAN)
def test_old_code_that_shows_nothing_in_any_case_is_no_evidence(
    tmp_path: Path, before: str, error: str, grader: str
) -> None:
    """It earns nothing because it does not run."""
    check = _graded(_gym(tmp_path, before)[0], grader)
    assert check.status == 'inconclusive'
    assert check.reason.startswith(
        f'No case shows what the old code in {BEFORE_FIX} does. It ended with "'
    )
    assert '". Make that file run by itself: ' in check.reason
    assert error in check.reason or 'error=None' in grader or 'cases=[]' in grader


@pytest.mark.parametrize('grader', _REPORTS.values(), ids=_REPORTS)
@pytest.mark.parametrize('before', [_BEFORE, _CRASHED], ids=['wrong', 'crash'])
def test_old_code_that_runs_is_evidence_whatever_the_grader_reports(
    tmp_path: Path, before: str, grader: str
) -> None:
    assert _graded(_gym(tmp_path, before)[0], grader).passed


# A verifier that calls the answer as {}, after something else of it that works.
_CALLS_IT = """
from deepgym_solution import load_solution


def verify(solution_path, test_cases_path=None):
    solution, cases = load_solution(solution_path), []
    for amounts, total in (((1, 2), 3), ((5,), 5), ((4, 4, 1), 9)):
        case = {{'id': str(amounts), 'passed': False, 'expected_summary': str(total)}}
        try:
            got = {}
            if type(got) is not int:  # As ten of DeepGym's own gyms name it.
                case['error'] = f'returned {{type(got).__name__}}, expected int'
            else:
                case.update(passed=got == total, actual_summary=repr(got))
        except Exception as exc:
            case['error'] = f'{{type(exc).__name__}}: {{exc}}'
        cases.append(case)
    passed = all(case['passed'] for case in cases)
    broke = any('Error: ' in case.get('error', '') for case in cases)
    return {{
        'schema_version': '1.0',
        'score': float(passed),
        'passed': passed,
        'cases': cases,
        'details': f'{{sum(case["passed"] for case in cases)}}/3 cases passed',
        'error_type': 'solution_error' if broke else None,
    }}
"""
_FIRST_WORKS = {
    'a constructor': (
        'solution.Cart(amounts).total()',
        'class Cart:\n    def __init__(self, amounts):\n        self.amounts = amounts\n\n'
        '    def total(self):\n        amounts = self.amounts\n        {}\n',
    ),
    'a plain value': (
        'solution.SCALE and solution.total(amounts)',
        'SCALE = 1\n\n\ndef total(amounts):\n        {}\n',
    ),
    'another function': (
        'solution.total(solution.clean(amounts))',
        'def clean(amounts):\n    return list(amounts)\n\n\ndef total(amounts):\n        {}\n',
    ),
}


_RAISES = 'from .money import top; return top(amounts)'
_OF_THE_FIXED_PART = {
    'raises in every case': (_RAISES, 'as the scaffold', 'inconclusive'),
    'raises, with no error type': (_RAISES, 'a plain zero', 'inconclusive'),
    'raises in one case': (
        'return max(amounts) if len(amounts) < 3 else amounts[9]',
        'as the scaffold',
        'pass',
    ),
    'returns the wrong type': ('return None', 'as the scaffold', 'pass'),
}


@pytest.mark.parametrize(
    ('old', 'grader', 'status'), _OF_THE_FIXED_PART.values(), ids=_OF_THE_FIXED_PART
)
@pytest.mark.parametrize(('call', 'answer'), _FIRST_WORKS.values(), ids=_FIRST_WORKS)
def test_a_part_that_works_is_no_evidence_when_the_fixed_part_never_does(
    tmp_path: Path, call: str, answer: str, old: str, grader: str, status: str
) -> None:
    gym = tmp_path / 'cart'
    (gym / BEFORE_FIX).parent.mkdir(parents=True)
    (gym / 'task.md').write_text('Add up the amounts.')
    (gym / 'verifier.py').write_text(_CALLS_IT.format(call))
    (gym / 'reference_solution.py').write_text(answer.format('return sum(amounts)'))
    (gym / BEFORE_FIX).write_text(answer.format(old))
    check = _graded(gym, _REPORTS[grader])
    assert check.status == status
    assert status == 'pass' or 'ImportError: ' in check.reason


# No bare score: nothing tells a script that broke from one that ran, if its verifier does not.
@pytest.mark.parametrize('grader', ['as the scaffold', 'a plain zero', 'no output'])
@pytest.mark.parametrize(
    ('added', 'evidence'),
    [
        ('from .rounding import HALF_UP\n', False),  # It prints nothing in any case.
        ('import sys\nif len(sys.stdin.read()) > 8: raise OSError("too long")\n', True),
    ],
    ids=['never-runs', 'some-cases-crash'],
)
def test_an_old_script_has_to_run_in_some_case_too(
    tmp_path: Path, added: str, evidence: bool, grader: str
) -> None:
    gym = scaffold('cents', 'script', tmp_path)
    (gym / BEFORE_FIX).parent.mkdir(parents=True)
    (gym / BEFORE_FIX).write_text(added + 'print(0)\n')
    check = _graded(gym, _REPORTS[grader])
    assert check.status == ('pass' if evidence else 'inconclusive')


def test_the_old_code_runs_as_often_as_the_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A verifier that draws its cases may pay the old code in one run and not in the next."""
    gym, _ = _gym(tmp_path, _BEFORE)
    real, scores = DeepGym.run_batch, iter([0.0, 0.0, 0.0, 0.4])

    def pay_the_last(
        dg: DeepGym, env: Environment, answers: Sequence[str], **options: object
    ) -> Mock:
        results = real(dg, env, answers, **options).results
        if set(answers) == {_BEFORE}:
            results = [r.model_copy(update={'score': next(scores)}) for r in results]
        return Mock(results=results)

    monkeypatch.setattr(DeepGym, 'run_batch', pay_the_last)
    status, checks = _qa(gym)
    assert status == 'fail' and checks[UNCHANGED_CHECK].score == 0.4
    assert next(scores, None) is None  # Four runs, as the reference had.


@pytest.mark.parametrize('before', [_BEFORE, _CRASHED], ids=['wrong', 'crash'])
def test_a_gym_that_ships_the_old_code_passes(tmp_path: Path, before: str) -> None:
    gym, note = _gym(tmp_path, before)
    for status, checks in (_gate(gym, note), _qa(gym)):
        assert status == 'pass', checks
        assert checks[UNCHANGED_CHECK].passed and checks[UNCHANGED_CHECK].score == 0


@pytest.mark.parametrize(
    ('before', 'said'),
    [
        (_NEW, 'The fix added in_cents (#12): there was [2Jnone before.'),
        (_DATA, '"""The source is a table: no code was fixed."""'),
    ],
    ids=['comment', 'string'],
)
def test_a_gym_that_says_why_there_was_no_code_passes_with_its_words(
    tmp_path: Path, before: str, said: str
) -> None:
    """No old code ran, so the check does not pass: the person reads why."""
    gym, note = _gym(tmp_path, before)
    for status, checks in (_gate(gym, note), _qa(gym)):
        assert status == 'pass', checks
        assert checks[UNCHANGED_CHECK].status == 'skip'
        assert checks[UNCHANGED_CHECK].details == f'{BEFORE_FIX} holds no code, but this: {said}'


_ASKS_FOR_THE_HELPER = """
_run_case, _grade = run_case, verify
def run_case(index, amount, function):
    if ',' in amount:
        function = lambda text: load_solution(answer).clean(text)
    return _run_case(index, amount, function)
def verify(solution_path, test_cases_path=None):
    global answer
    answer = solution_path
    return _grade(solution_path, test_cases_path)
"""


@pytest.mark.parametrize('named', [False, True])
def test_a_case_that_asks_for_a_helper_of_the_fix_needs_a_task_that_says_so(
    tmp_path: Path, named: bool
) -> None:
    """A right answer that calls it something else, or does without, would get nothing."""
    gym, note = _gym(tmp_path, _BEFORE, _ASKS_FOR_THE_HELPER)
    for answer in (gym / 'reference_solution.py', *gym.glob('controls/must_[pz]*/*.py')):
        with answer.open('a') as file:  # The agent gives each of its own answers the helper.
            file.write('\n\ndef clean(text):\n    return in_cents(text)\n')
    if named:
        with (gym / 'task.md').open('a') as task:
            task.write('\nAdd a function `clean` that does the same.\n')
    status, checks = _gate(gym, note)
    assert (status, checks[UNCHANGED_CHECK].passed) == (
        ('pass', True) if named else ('inconclusive', False)
    )
    asked = "case 'case_7' asks for `clean`, a name that only the reference has."
    assert (asked in checks[UNCHANGED_CHECK].details) != named


@pytest.mark.parametrize('before', [None, '', '#\n'], ids=['missing', 'empty', 'no-words'])
def test_a_gym_from_a_fix_without_the_old_code_is_undecided_and_says_what_to_add(
    tmp_path: Path, before: str | None
) -> None:
    gym, note = _gym(tmp_path, before)
    status, checks = _gate(gym, note)
    assert status == 'inconclusive'
    undecided = {n: c.details for n, c in checks.items() if c.status == 'inconclusive'}
    assert undecided == {'build_evidence': f'Missing: {MISSING_OLD_CODE}'}
    # Nothing shows QA that the gym is one of a fix. Nor is one of a dataset or a workflow.
    assert _qa(gym)[0] == _gate(gym, note, fix=False)[0] == 'pass'


def test_an_old_version_that_nobody_can_read_fails_the_controls(tmp_path: Path) -> None:
    gym, _ = _gym(tmp_path, _BEFORE)
    (gym / BEFORE_FIX).write_bytes(b'\xff')
    status, checks = _qa(gym)
    assert status == 'fail' and UNCHANGED_CHECK not in checks
    assert checks['controls'].details == f'{BEFORE_FIX} could not be read: it is not UTF-8 text'


@pytest.mark.parametrize('kind', ['repo-patch', 'multi-turn'])
def test_a_patch_and_an_episode_ship_no_old_code(tmp_path: Path, kind: Kind) -> None:
    """The builder grades a patch that changes nothing, and an episode starts from the old
    files."""
    gym = scaffold('cents', kind, tmp_path / 'envs')
    if kind == 'repo-patch':  # One more wrong answer there, however it is called.
        (gym / BEFORE_FIX).parent.mkdir(parents=True, exist_ok=True)
        (gym / BEFORE_FIX).write_text(_BEFORE)
    note = tmp_path / 'SOURCE.md'
    note.write_text('A fix and its parent revision.')
    report = gate_build(gym, 'local', note, fix=True)
    names = [check.name for check in report.checks]
    assert names.count(UNCHANGED_CHECK) == (kind == 'repo-patch')  # Of the QA gate itself.
    assert not [check for check in report.checks if MISSING_OLD_CODE in check.details]


def test_an_old_script_without_the_cases_of_the_reference_never_ran(tmp_path: Path) -> None:
    """Its grader gives a script that broke a plain 0, and names no error type."""
    gym = scaffold('cents', 'script', tmp_path)
    (gym / BEFORE_FIX).parent.mkdir(parents=True)
    (gym / BEFORE_FIX).write_text('from .rounding import HALF_UP\nprint(0)\n')
    drops = "grade.update(error_type=None, cases=[]) if grade['error_type'] else None"
    assert _graded(gym, drops).status == 'inconclusive'


@pytest.fixture
def channel(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """The QA an agent asks for during its session, as the build opens it."""
    opened = Mock(wraps=preview_channel)
    monkeypatch.setattr('deepgym.factory.builder.preview_channel', opened)
    return opened


@pytest.fixture
def gate(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """What checks the gym of a build, for the builder and for its agent."""
    gate = Mock(return_value=a_report('pass'))
    monkeypatch.setattr('deepgym.factory.builder.gate_build', gate)
    return gate


@pytest.mark.usefixtures('bare_host', 'builds_dir')
@pytest.mark.parametrize('tracked', [True, False])
def test_a_source_with_a_history_makes_its_gym_one_of_a_fix(
    tracked: bool,
    tmp_path: Path,
    source: Path,
    channel: Mock,
    gate: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """For the gate, and for the QA during the session, which would else pass what it stops."""
    if tracked:
        subprocess.run(['git', 'init', '--quiet', str(tmp_path)], check=True)
    _install('claude', source, 'left_a_gym', tmp_path, monkeypatch)
    build(str(source), 'claude', tmp_path / 'out', headless=True, mode='docker')
    channel.call_args.kwargs['gate'](source)
    assert [call.kwargs['fix'] for call in gate.call_args_list] == [tracked, tracked]


@pytest.mark.usefixtures('bare_host', 'builds_dir')
@pytest.mark.parametrize(
    ('url', 'fix'),
    [('https://github.com/a/b/pull/7', True), ('https://example.com/tickets.csv', False)],
)
def test_a_page_of_a_github_repository_is_a_fix_too(
    url: str,
    fix: bool,
    tmp_path: Path,
    channel: Mock,
    gate: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _launch('claude', url, tmp_path, monkeypatch, headless=True)
    channel.call_args.kwargs['gate'](tmp_path)
    assert gate.call_args.kwargs['fix'] == fix
