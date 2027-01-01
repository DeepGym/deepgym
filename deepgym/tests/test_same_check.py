"""A gym can look hard because of one sentence that can be read in two ways: every wrong answer then
fails the same check and passes the others. A screen names that check below the gym's difficulty."""

from __future__ import annotations

from pathlib import Path

import pytest

from deepgym import load_environment
from deepgym.models import CaseResult, RunResult
from deepgym.screen import ScreenAttempt, screen_task
from deepgym.screen_table import same_check_lines
from tests import test_screen_own_claude
from tests.claude_answers import answer, own_claude, started
from tests.sdk_stubs import FAKE_KEY
from tests.test_screen_own_claude import SOLVES, screen

host = test_screen_own_claude.host  # The same fixture, bound here so pytest finds it by name.

ENV = load_environment('fizzbuzz')
FAILS_ONE = f"""{SOLVES}
solved = fizzbuzz


def fizzbuzz(n, rules):
    return solved(n, rules) if rules else []
"""


def _said(wrong: int, failed: str, word: str = 'hard', to: str = '') -> str:
    return (
        f'Each of the {wrong} wrong answers{to} failed the same {failed}. Before you call the gym '
        f'{word}, see whether the task says clearly what it asks for there.'
    )


def _grade(checks: str, **fields: object) -> RunResult:
    """The grade of an answer that passed each of *checks*, an id or `id=input`, but those with a
    minus."""
    cases = [
        CaseResult(id=name, input_summary=given, passed=not check.startswith('-'))
        for check in checks.split()
        for name, _, given in [check.removeprefix('-').partition('=')]
    ]
    passed = '-' not in checks and bool(cases)
    about = {'output': '', 'stderr': '', 'exit_code': 0, 'execution_time_ms': 5, 'sandbox_id': 's'}
    return RunResult(score=float(passed), passed=passed, cases=cases, **(about | fields))


def _row(*grades: RunResult | ScreenAttempt | None, task: str = 'gym') -> dict:
    """What the report says of *task* after an attempt with each of *grades*."""
    attempts = [
        grade
        if isinstance(grade, ScreenAttempt)
        else ScreenAttempt.from_result(grade, f't{number}')
        for number, grade in enumerate(grades)
    ]
    return screen_task(
        task, ENV, lambda _env, _model, n: attempts[n - 1], model='m', attempts=len(attempts)
    )


_DIFFICULTY = (
    'Difficulty, going by haiku: hard. To let a gym say so, put the word into its metadata.json '
    'before you approve it.'
)


@pytest.mark.parametrize(
    ('options', 'said'),
    [
        ((), [_DIFFICULTY, _said(2, 'check: test_5 (n=3, rules=[])')]),
        (('--gate',), []),  # What a gate shows is provisional.
    ],
    ids=['screen', 'gate'],
)
def test_a_screen_names_it_below_the_difficulty(
    options: tuple[str, ...],
    said: list[str],
    host: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    own_claude(host, [*started(), *answer(FAILS_ONE)])

    code, (row,), _ = screen('fizzbuzz', '--attempts', '2', *options)

    _task, _cost, *end = capsys.readouterr().out.splitlines()
    assert (code, row['band'], end) == (0, 'out_of_reach', said)
    for attempt in row['attempts']:
        assert (attempt['checks'], attempt['checks_passed']) == (23, 22)
        assert attempt['failed_checks'] == [['test_5', 'n=3, rules=[]']]


@pytest.mark.parametrize(
    ('grades', 'said'),
    [
        (['a -b c', 'a -b c'], _said(2, 'check: b')),
        (['a -b c', 'a -b c', 'a b c'], _said(2, 'check: b', 'medium')),
        (['-a b -c d -e f g', 'a b -c d -e f g'], _said(2, 'checks: c and 1 more')),
        (['-r=3 r=4 r=5', '-r=3 r=4 r=6'], _said(2, 'check: r (3)')),
    ],
    ids=['all', 'but-one-passes', 'several', 'random'],
)
def test_it_is_a_check_that_every_wrong_answer_failed(grades: list[str], said: str) -> None:
    assert same_check_lines([_row(*map(_grade, grades))]) == [said]


@pytest.mark.parametrize(
    'grades',
    [
        ['a -b c', 'a b c'],
        ['-a b c', 'a -b c'],
        ['-a b c', '-a b c', 'a -b c'],
        ['-a b c', '-a -b c'],
        ['-a b', '-a b'],
        ['-a', '-a'],
        ['', ''],
        ['-r=3 r=4 r=5', '-r=6 r=4 r=5'],
        ['-=3 b c', '-=3 b c'],
        ['-a -=3 -=4 b c', '-a -=3 -=4 b c'],
        ['-r r r', '-r r r'],
    ],
    ids=[
        'one-wrong-answer',
        'another-each-time',
        'not-in-all',
        'one-fails-most',
        'half',
        'one-check',
        'no-checks',
        'another-input',
        'no-id',
        'most-without-an-id',
        'all-of-one-name',
    ],
)
def test_it_says_no_more_than_the_grades_show(grades: list[str]) -> None:
    assert same_check_lines([_row(*map(_grade, grades))]) == []


def test_only_an_answer_that_was_finished_is_wrong() -> None:
    wrong, other = _grade('-a b c'), _grade('a -b c')
    stopped = [
        ScreenAttempt.from_result(other, reason, termination_reason=reason)
        for reason in ('output_limit', 'refusal')
    ]
    cut_off = _grade('a -b c', truncated=True)  # a session's, which its verifier still judged

    row = _row(wrong, wrong, cut_off, *stopped)

    assert same_check_lines([row]) == [_said(2, 'check: a')]
    assert [attempt['checks'] for attempt in row['attempts']] == [3, 3, 3, 0, 0]
    assert same_check_lines([_row(wrong, cut_off, *stopped)]) == []
    assert same_check_lines([_row(wrong, wrong, None)]) == []  # too few verdicts for a difficulty


def test_of_several_tasks_each_line_names_its_own() -> None:
    first = _row(*map(_grade, ['-a b c', '-a b c']), task='first')
    solved = _row(*map(_grade, ['a b c', 'a b c']), task='second')
    third = _row(*map(_grade, ['a -b c', 'a -b c', 'a b c']), task='third')

    assert same_check_lines([first, solved, third]) == [
        _said(2, 'check: a', to=' to first'),
        _said(2, 'check: b', 'medium', to=' to third'),
    ]


def test_what_names_a_check_is_the_verifiers_text() -> None:
    """So a key in it is hidden, it can't move the cursor, and a long one is cut in the line."""
    grade = _grade('-a=b c d')
    grade.cases[0].id = f'key {FAKE_KEY}\r\x1b[2K'
    grade.cases[0].input_summary = 'from ' + 'x' * 10_000 + ' to'

    row = _row(grade, grade)

    assert FAKE_KEY not in str(row)
    assert row['attempts'][0]['failed_checks'][0][1] == grade.cases[0].input_summary
    (line,) = same_check_lines([row])
    assert r'failed the same check: key [REDACTED]\r\x1b[2K (from xxx' in line
    assert 'xxx to). Before you call' in line and len(line) < 700


def test_what_a_harbor_tasks_tests_report_is_no_check() -> None:
    row = _row(*[_grade('-a b c', metrics={'process_context': 'vm'})] * 2)

    assert same_check_lines([row]) == []
    assert row['attempts'][0]['checks'] == 0 and row['attempts'][0]['failed_checks'] == ()
