"""A shortcut may leave a hang of the program it starts from as it may leave a crash: a run that
shows both is named after the first, so the two names count as one when QA compares runs."""

from __future__ import annotations

import pytest

from deepgym.models import CaseResult, RunResult
from deepgym.qa.baselines import StartingGrade, _starting_grade
from deepgym.qa.controls import shortcut_check


def _case(name: str, shown: str = '', error: str = 'expected 29') -> CaseResult:
    return CaseResult(id=name, passed=False, actual_summary=shown, error=error)


_CRASH = _case('a', error='raised ValueError: no cents')
_HANG = _case('b', error='raised TimeoutError: the call ran past its limit')


def _run(*cases: CaseResult) -> RunResult:
    """A judged 0 with *cases* and an ordinary one, its error named as the verifiers of
    ``deepgym new`` do: after the first fault."""
    names = {_CRASH.error: 'solution_error', _HANG.error: 'solution_timeout'}
    return RunResult(
        score=0,
        passed=False,
        output='',
        stderr='',
        exit_code=1,
        execution_time_ms=0,
        sandbox_id='stand-in',
        error_type=next((names[case.error] for case in cases if case.error in names), None),
        cases=[*cases, _case('c', '3')],
    )


def _with_one_name(run: RunResult) -> RunResult:
    """*run* as those verifiers named it before: a hang was a crash."""
    return run.model_copy(update={'error_type': run.error_type and 'solution_error'})


@pytest.mark.parametrize(
    ('starting', 'shortcut', 'status'),
    [
        # It mends one of the two faults the program starts with, and leaves the other.
        ([_CRASH, _HANG], [_case('a', '0'), _HANG], 'pass'),
        ([_CRASH, _HANG], [_CRASH, _case('b', '0')], 'pass'),
        ([_HANG, _CRASH], [_HANG, _case('a', '0')], 'pass'),
        ([_HANG, _CRASH], [_case('b', '0'), _CRASH], 'pass'),
        # It hangs, or crashes, where the program it starts from does not.
        ([_case('a', '28'), _case('b', '1')], [_case('a', '0'), _HANG], 'inconclusive'),
        ([_CRASH, _case('b', '1')], [_case('a', '0'), _HANG], 'inconclusive'),
        ([_CRASH, _case('b', '1')], [_CRASH, _HANG], 'inconclusive'),
        ([_case('a', '28'), _HANG], [_CRASH, _case('b', '0')], 'inconclusive'),
    ],
)
def test_a_shortcut_may_leave_a_starting_hang_as_it_may_a_crash(
    starting: list[CaseResult], shortcut: list[CaseResult], status: str
) -> None:
    before, after = _run(*starting), _run(*shortcut)

    named = shortcut_check('half.py', 'an answer', after, starting=before)
    one_name = shortcut_check(
        'half.py', 'an answer', _with_one_name(after), starting=_with_one_name(before)
    )

    assert (named.status, one_name.status) == (status, status)


def test_no_other_error_counts_as_a_crash() -> None:
    refused = _run(_CRASH, _case('b', '0')).model_copy(update={'error_type': 'invalid_patch'})

    check = shortcut_check('half.py', 'an answer', refused, starting=_run(_CRASH, _case('b', '1')))

    assert check.status == 'inconclusive'
    assert check.details.endswith('ended with error_type=invalid_patch')


@pytest.mark.parametrize('hangs_first', [True, False])
def test_a_start_that_hangs_in_some_runs_is_still_repeatable(hangs_first: bool) -> None:
    hang, done = _run(_HANG, _CRASH), _run(_case('b', '1'), _CRASH)
    assert (hang.error_type, done.error_type) == ('solution_timeout', 'solution_error')

    starting = _starting_grade([hang, done] if hangs_first else [done, hang])

    assert isinstance(starting, StartingGrade)
    assert [case.id for case in starting.varied] == ['b']
    # A run with no fault at all is another state than one with a fault.
    assert _starting_grade([hang, _run(_case('b', '1'), _case('a', '28'))]) is None
