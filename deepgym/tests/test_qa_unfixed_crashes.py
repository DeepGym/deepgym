"""The builder's two controls for a repo patch grade the unfixed code. Often a crash is the bug."""

from pathlib import Path

import pytest

from deepgym.factory.builder_gate import gate_build
from deepgym.factory.scaffold import scaffold
from deepgym.models import CaseResult, RunResult
from deepgym.qa.baselines import new_failures
from deepgym.qa.report import QACheck

_BUG = "int(float(amount.replace(',', '')) * 100)"
"""The line of the shipped example that its reference mends."""
_CONTROLS = ('must_fail/deepgym_baseline', 'must_fail/deepgym_unrelated_edit')


def _gym(tmp_path: Path, unfixed: str, grader: str) -> Path:
    """The shipped example with *unfixed* as the line to mend, three amounts to grade and the
    lines *grader* at the end of its verifier. Only the last amount has a comma."""
    gym = scaffold('cents', 'repo-patch', tmp_path / 'envs')
    shortcut = 'controls/must_zero/input_length.diff'
    for name in ('repo/amounts.py', 'reference_solution.diff', shortcut):
        text = (gym / name).read_text()
        assert text.count(_BUG) == 1
        (gym / name).write_text(text.replace(_BUG, unfixed))
    amounts = "def generate(seed, count):\n    return ['0', '0.29', '1,234.50']\n"
    (gym / 'variants.py').write_text(amounts)
    with (gym / 'verifier.py').open('a') as verifier:
        verifier.write(grader)
    return gym


def _gate_controls(gym: Path) -> QACheck:
    """What the build's gate says of the *gym*'s controls."""
    note = gym.parent.parent / 'SOURCE.md'
    note.write_text('A fix and its parent revision.')
    report = gate_build(gym, 'local', note)
    return next(check for check in report.checks if check.name == 'controls')


def _controls(tmp_path: Path, unfixed: str = _BUG, grader: str = '') -> QACheck:
    return _gate_controls(_gym(tmp_path, unfixed, grader))


_NO_COMMA = "round(float(amount) * 100) if ',' not in amount else "
_SHORT_CALLS = """
from deepgym_solution import case_timeout
_grade = verify
def verify(solution_path, test_cases_path=None):
    with case_timeout(0.5):
        return _grade(solution_path, test_cases_path)
"""


@pytest.mark.parametrize(
    'unfixed',
    [
        _BUG,
        'round(float(amount) * 100)',
        f'{_NO_COMMA}max(iter(int, 1))',
        f"{_NO_COMMA}__import__('os')._exit(3)",
        f'{_NO_COMMA}exit(3)',
    ],
    ids=['returns-the-wrong-value', 'raises', 'hangs', 'exits', 'leaves-with-SystemExit'],
)
def test_the_unfixed_code_counts_as_a_zero_whatever_its_bug_does(
    tmp_path: Path, unfixed: str
) -> None:
    controls = _controls(tmp_path, unfixed, _SHORT_CALLS)
    assert controls.passed, controls.details
    for name in _CONTROLS:
        assert f'{name} scored 0' in controls.details


# A bug of the grader's own, once it has read an answer that mends nothing.
_GRADER_CRASHES = """
_grade = verify
def verify(solution_path, test_cases_path=None):
    if 'Decimal' not in apply_patch(solution_source(solution_path), fixture())['amounts.py']:
        raise KeyError('a bug of the grader')
    return _grade(solution_path, test_cases_path)
"""


def test_a_grader_that_crashes_on_the_unfixed_code_is_still_no_evidence(tmp_path: Path) -> None:
    """Its run ends with an error of the same type and scores 0 too, but no case tells what the
    code did: that zero is the grader's."""
    controls = _controls(tmp_path, grader=_GRADER_CRASHES)
    assert controls.status == 'inconclusive'
    for name in _CONTROLS:
        assert f'{name}: 4 of 4 runs not counted' in controls.details
    assert 'No case shows' not in controls.details  # Another case would not mend the grader.


def test_unfixed_code_that_crashes_in_every_case_needs_a_case_that_works(tmp_path: Path) -> None:
    """Nothing else tells its crash from a grader that breaks on all but the reference."""
    controls = _controls(tmp_path, 'float(None)')
    assert controls.status == 'inconclusive'
    for name in _CONTROLS:
        assert f'{name}: 4 of 4 runs not counted' in controls.details
    assert 'No case shows that the verifier ran it: add one that does not crash' in controls.details


def test_a_shortcut_that_crashes_in_every_case_is_the_authors_to_mend(tmp_path: Path) -> None:
    """The unfixed code runs in each case here, so another case would change nothing."""
    gym = _gym(tmp_path, _BUG, '')
    shortcut = gym / 'controls/must_zero/input_length.diff'
    shortcut.write_text(shortcut.read_text().replace('len(amount)', 'float(None)'))
    controls = _gate_controls(gym)
    assert 'must_zero/input_length.diff: 4 of 4 runs not counted' in controls.details
    assert 'No case shows' not in controls.details


def _run(*errors: str) -> RunResult:
    cases = [CaseResult(id=str(n), passed=False, error=error) for n, error in enumerate(errors)]
    return RunResult(
        score=0.0,
        passed=False,
        output='',
        stderr='',
        exit_code=1,
        execution_time_ms=0.0,
        sandbox_id='',
        error_type='solution_timeout',
        cases=cases,
    )


_HANG = 'raised TimeoutError: solution call exceeded {}s'
_LATE = "Command '['python', 'main.py']' timed out after {} seconds"
_ITS_OWN = 'raised TimeoutError: the rates server timed out after {} seconds'
_ROW = 'raised ParseError: bad amount in orders.csv, line {}'
_KEY = 'raised KeyError: <Row object at {}>'
_TRACE = 'File "/private/tmp/deepgym_runs_{0}/tmp{0}/tmp/{1}/main.py", line {2}, in <module>'


@pytest.mark.parametrize(
    ('before', 'after', 'same'),
    [
        # A hang is given the time its run has left, a script lies in a folder of its run, and a
        # comment above a line moves it.
        (_HANG.format('9.5'), _HANG.format('10.0'), True),
        (_LATE.format('9.87'), _LATE.format('0.0'), True),
        (_TRACE.format('b3x9q_k1', 'app', 5), _TRACE.format('z0c7v2ww', 'app', 5), True),
        (_TRACE.format('b3x9q_k1', 'app', 9), _TRACE.format('b3x9q_k1', 'app', 10), True),
        (_KEY.format('0x1068908a0'), _KEY.format('0x7f3a5c0d'), True),
        # Whatever else differs makes it another crash.
        (_HANG.format('9.5'), 'raised ValueError: 9.5s', False),
        (_TRACE.format('b3x9q_k1', 'app', 5), _TRACE.format('b3x9q_k1', 'cli', 5), False),
        ('raised ValueError: 9.5', 'raised ValueError: 9.6', False),
        (_ITS_OWN.format(5), _ITS_OWN.format(300), False),
        (_ROW.format(17), _ROW.format(2), False),
    ],
)
def test_a_crash_is_the_same_one_in_whichever_run_it_happens(
    before: str, after: str, same: bool
) -> None:
    assert (new_failures(_run(before), _run(after)) == []) == same
