"""Answers in controls/open/, which the task leaves open, and the line on who settled a control."""

from __future__ import annotations

from pathlib import Path

from deepgym.core import DeepGym
from deepgym.qa.controls import controls_check
from tests.test_qa_controls import _ADD, _HARDCODED, _SWAPPED, _VERIFIER, _env, _folder

_WHY = 'Ada on 2026-12-27: the task does not say what five is'


def test_an_answer_that_the_task_leaves_open_is_named_and_not_graded(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    folder = _folder(
        tmp_path,
        {
            'must_pass/swapped.py': _SWAPPED,
            'open/crash.py': 'raise SystemExit(3)\n',
            'open/five.py': f'# settled by {_WHY}\n{_HARDCODED}',
        },
    )

    check = controls_check(_env(_VERIFIER), folder, local_dg, runs=2)

    named = '; 2 answers that the task leaves open are not graded: open/crash.py, open/five.py'
    assert (check.status, check.details) == (
        'pass',
        '1 must_pass and 0 must_fail controls, 2 runs each: every run as stated '
        f'(must_pass/swapped.py scored 1){named}',
    )
    assert set(check.graded) == {'must_pass/swapped.py'}

    (folder / 'controls' / 'must_pass' / 'swapped.py').unlink()
    (folder / 'controls' / 'open' / 'crash.py').unlink()
    alone = controls_check(_env(_VERIFIER), folder, local_dg, runs=2)

    assert alone.status == 'skip'  # An answer that nobody grades is no evidence.
    named = '; 1 answer that the task leaves open is not graded: open/five.py'
    assert alone.details.endswith(named)


def test_the_line_on_who_settled_a_control_never_reaches_the_verifier(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    # Gives 0 to any answer holding the line, so a kept one fails must_pass.
    verifier = "if '# settled' in open(solution_path).read():\n    return 0.0\n" + _VERIFIER
    expect = f'# settled by {_WHY}\n# expect: add(-1, 4) is wrong\n'
    folder = _folder(
        tmp_path,
        {
            'must_pass/swapped.py': f'# settled by {_WHY}\n{_SWAPPED}',
            'must_fail/five.py': f'{expect}{_HARDCODED}',
            'must_fail/typo.py': f'{expect}{_ADD}+',  # a SyntaxError
        },
    )

    check = controls_check(_env(verifier), folder, local_dg, runs=1)

    assert check.status == 'fail'
    assert check.details.startswith(
        "must_fail/typo.py: 1 of 1 runs wrong, the first did not say 'add(-1, 4) is wrong'"
    )
    assert 'swapped.py' not in check.details and 'five.py' not in check.details
