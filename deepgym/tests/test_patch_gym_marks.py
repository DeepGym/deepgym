"""A gym whose reference is a patch marks its equal mutants as a function's does: by id, with a
reason, beside the verifier."""

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from deepgym.cli import main
from deepgym.core import DeepGym
from deepgym.factory.approval import APPROVAL_FILE, approval_check
from deepgym.models import Environment
from deepgym.qa.patch_mutants import PatchMutant, patch_mutants, patch_mutation_check
from deepgym.registry import load_environment_dir
from tests.test_qa_mutants import needs_sandbox

_SHIPPED = 'def add(x):\n    return x\n'
_FIX = """\
--- a/f.py
+++ b/f.py
@@ -1,2 +1,2 @@
 def add(x):
-    return x
+    return x + max(1, 0)
"""
_EQUAL = ('0 -> 1', '0 -> -1')
"""The edits of the fix that change nothing: max(1, n) is 1 for each of these n."""
_VERIFIER = """\
from deepgym_solution import apply_patch, load_files, solution_source

SHIPPED = {{'f.py': {shipped!r}}}


def verify(solution_path, test_cases_path=None):
    try:
        files = apply_patch(solution_source(solution_path), SHIPPED)
    except ValueError as exc:
        return {{'score': 0.0, 'passed': False, 'details': str(exc)}}
    add = load_files(files, 'f.py').add
    cases = [
        {{'id': str(x), 'passed': bool(right), 'actual_summary': {shown}}}
        for x, right in [{cases}]
    ]
    passed = all(case['passed'] for case in cases)
    return {{'score': {score}, 'passed': passed, 'cases': cases}}
"""
_STRONG = '(1, add(1) == 2), (5, add(5) == 6)'
_WEAK = '(1, add(1) not in (None, 1)), (2, add(2) is not None)'
"""Refuses no answer and the shipped one, and takes any other number."""


def _gym(
    folder: Path, cases: str, marks: object = None, *, fix: str = _FIX, **verifier: str
) -> Path:
    """A patch gym in *folder* that grades *cases*, with *marks* beside its verifier if any."""
    (folder / 'task.md').write_text('add(x) should return the next number.')
    (folder / 'f.py').write_text(_SHIPPED)
    (folder / 'reference_solution.diff').write_text(fix)
    (folder / 'metadata.json').write_text('{"support_files": ["f.py"]}')
    parts = {'shipped': _SHIPPED, 'cases': cases, 'score': 'float(passed)', 'shown': 'repr(add(x))'}
    (folder / 'verifier.py').write_text(_VERIFIER.format(**{**parts, **verifier}))
    if marks is not None:
        (folder / 'equivalent_mutants.json').write_text(json.dumps(marks))
    return folder


def _env(folder: Path) -> Environment:
    env = load_environment_dir(folder)
    assert isinstance(env, Environment)
    return env


def _mutants(*edits: str, fix: str = _FIX, shipped: str = _SHIPPED) -> list[PatchMutant]:
    """The mutants of *fix* whose descriptions end with *edits*, all of them if none is named."""
    found = patch_mutants(fix, {'f.py': shipped}).mutants
    if not edits:
        return list(found)
    return [next(m for m in found if m.description.endswith(edit)) for edit in edits]


def _labels(mutants: Sequence[PatchMutant], note: str = '') -> str:
    return '; '.join(mutant.label + note for mutant in mutants)


def _excused(mutants: Sequence[PatchMutant], reason: str) -> str:
    """What the report says of marks that hold."""
    return (
        f"{len(mutants)} more are marked as behaving like the reference, so they don't count. "
        'Reasons from `equivalent_mutants.json`:'
        + ''.join(f'\n  - {mutant.label}: {reason}' for mutant in mutants)
    )


@needs_sandbox
def test_a_survivor_is_named_by_the_id_that_marks_it(tmp_path: Path, local_dg: DeepGym) -> None:
    equal = _mutants(*_EQUAL)

    unmarked = patch_mutation_check(_env(_gym(tmp_path, _STRONG)), local_dg)

    assert (unmarked.status, unmarked.details) == (
        'fail',
        '5/7 native patch mutants killed in local mode; verifier too weak, survived: '
        + _labels(equal, ' (same reported outcomes as the reference)')
        + '; if one behaves like the reference, put its id in `equivalent_mutants.json` with '
        'the reason',
    )

    marks = {mutant.id: 'max(1, n) is 1' for mutant in equal}
    marked = patch_mutation_check(_env(_gym(tmp_path, _STRONG, marks)), local_dg)

    assert (marked.status, marked.details) == (
        'pass',
        '5/5 native patch mutants killed in local mode; ' + _excused(equal, 'max(1, n) is 1'),
    )


@needs_sandbox
def test_a_mark_does_not_hold_if_a_case_shows_another_result(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    equal, others = _mutants(*_EQUAL), _mutants('Add -> Sub', '1 -> 2')
    marks = {mutant.id: 'does the same' for mutant in [*equal, *others]}

    check = patch_mutation_check(_env(_gym(tmp_path, _WEAK, marks)), local_dg)

    assert (check.status, check.details) == (
        'fail',
        f'3/5 native patch mutants killed in local mode; verifier too weak, survived: '
        f'{_labels(others)}; '
        'marked, though a case shows another result than for the reference, or its cases cannot '
        f'be compared: {_labels(others)}; ' + _excused(equal, 'does the same'),
    )


_GUARD = """\
--- a/f.py
+++ b/f.py
@@ -1,2 +1,4 @@
 def share(n):
+    if n == 0:
+        return 0
     return 100 // n
"""
_FORGETS_CRASHES = """\
from deepgym_solution import apply_patch, load_files, solution_source

SHIPPED = {'f.py': 'def share(n):\\n    return 100 // n\\n'}


def verify(solution_path, test_cases_path=None):
    files = apply_patch(solution_source(solution_path), SHIPPED)
    share = load_files(files, 'f.py').share
    cases = []
    for n, want in ((4, 25), (2, 50), (0, 0)):
        try:
            got = share(n)
            cases.append({'id': str(n), 'passed': got == want, 'actual_summary': repr(got)})
        except Exception as exc:
            cases.append({'id': str(n), 'passed': False, 'error': f'raised {exc!r}'})
    judged = [case for case in cases if 'error' not in case]
    score = sum(case['passed'] for case in judged) / len(judged)
    crashed = 'solution_error' if len(judged) < len(cases) else None
    return {'score': score, 'passed': score == 1.0, 'cases': cases, 'error_type': crashed}
"""


@needs_sandbox
def test_a_mark_does_not_hold_if_the_cases_cannot_be_compared(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    # Without its guard the fix crashes in a case, which the score forgets.
    shipped = 'def share(n):\n    return 100 // n\n'
    (unguarded,) = _mutants('dropped `if n == 0:\n    return 0`', fix=_GUARD, shipped=shipped)
    gym = _gym(tmp_path, '', {unguarded.id: 'does the same'}, fix=_GUARD)
    (gym / 'f.py').write_text(shipped)
    (gym / 'verifier.py').write_text(_FORGETS_CRASHES)

    check = patch_mutation_check(_env(gym), local_dg)

    assert check.status == 'fail'
    assert f'or its cases cannot be compared: {unguarded.label}' in check.details
    assert 'run 1 scored 1.0 with 2/3 cases passed' in check.details


@needs_sandbox
def test_a_mark_that_fits_no_survivor_is_said_and_excuses_nothing(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    equal, (up,) = _mutants(*_EQUAL), _mutants('1 -> 2')
    marks = {mutant.id: 'max(1, n) is 1' for mutant in equal} | {
        up.id: 'no',
        '000000000000': 'gone',
    }

    check = patch_mutation_check(_env(_gym(tmp_path, _STRONG, marks)), local_dg)

    assert check.status == 'pass'
    assert (
        f'; stale marks in `equivalent_mutants.json`: {up.label} (killed); '
        '000000000000 (not among these mutants); 2 more are marked' in check.details
    )


@needs_sandbox
def test_a_marked_mutant_that_crashes_in_every_case_is_not_called_killed(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    fix = _FIX.replace('max(1, 0)', '1 // 1')
    *_, crash = _mutants(fix=fix)
    gym = _gym(tmp_path, _STRONG, {crash.id: 'same'}, fix=fix)

    check = patch_mutation_check(_env(gym), local_dg)

    assert check.status == 'inconclusive'
    assert f'inconclusive: {crash.label} (error_type=solution_error' in check.details
    assert 'stale' not in check.details


@needs_sandbox
def test_a_marked_mutant_that_nothing_judged_is_not_called_killed(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    (down,) = _mutants('Add -> Sub')
    # Refuses `x - 1` by its text and never calls it, so nothing shows that the version ran.
    cases = "(1, 'x - ' not in files['f.py'] and add(1) == 2), (5, True)"
    gym = _gym(tmp_path, cases, {down.id: 'same'}, shown="''")

    check = patch_mutation_check(_env(gym), local_dg)

    assert f'inconclusive: {down.label} (did not execute' in check.details
    assert 'stale' not in check.details


@needs_sandbox
def test_with_every_mutant_marked_nothing_tested_the_verifier(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    every = _mutants()
    marks = {mutant.id: 'same' for mutant in every}
    gym = _gym(tmp_path, '(1, [add(1)])', marks, shown="''")

    check = patch_mutation_check(_env(gym), local_dg)

    assert (check.status, check.details) == (
        'inconclusive',
        '0/0 native patch mutants killed in local mode; ' + _excused(every, 'same'),
    )


@needs_sandbox
def test_a_mark_does_not_excuse_a_score_that_contradicts_its_cases(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    (up,) = _mutants('1 -> 2')
    gym = _gym(tmp_path, _STRONG, {up.id: 'same'}, score='1.0')

    check = patch_mutation_check(_env(gym), local_dg)

    assert check.status == 'fail'
    assert f'{up.label}: verifier score inconsistent with its cases' in check.details
    assert 'more are marked' not in check.details and 'more is marked' not in check.details


def test_an_id_that_is_given_twice_fails_the_check(tmp_path: Path) -> None:
    gym = _gym(tmp_path, _STRONG)
    (gym / 'equivalent_mutants.json').write_text('{"655c94e0c9a2": "one", "655c94e0c9a2": "two"}')

    check = patch_mutation_check(_env(gym), MagicMock(spec=DeepGym))

    assert (check.status, check.details) == ('fail', 'equivalent_mutants.json: duplicate key')


def test_a_change_of_the_shipped_file_renames_every_mutant() -> None:
    # The diff is the same, and so is each mutant's. Only what the fix is put on differs.
    before, after = (_mutants(shipped=f'{_SHIPPED}LIMIT = {limit}\n') for limit in (1, 2))

    assert [mutant.source for mutant in before] == [mutant.source for mutant in after]
    assert not {mutant.id for mutant in before} & {mutant.id for mutant in after}


@pytest.mark.parametrize(
    'marks', [['655c94e0c9a2'], {'655c94e0c9a2': ''}, {'655c94e0c9a2': 'a\nb'}]
)
def test_a_mark_without_a_one_line_reason_fails_the_check_before_any_mutant_runs(
    tmp_path: Path, marks: object
) -> None:
    dg = MagicMock(spec=DeepGym)

    check = patch_mutation_check(_env(_gym(tmp_path, _STRONG, marks)), dg)

    assert check.status == 'fail'
    assert check.details.endswith(
        'must be a JSON object that gives each mutant id a one-line reason'
    )
    dg.run_batch.assert_not_called()


@needs_sandbox
def test_an_approval_keeps_the_marks_and_their_reasons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gym = tmp_path / 'gym'
    (gym / 'controls' / 'must_zero').mkdir(parents=True)
    _gym(gym, _STRONG, {mutant.id: 'max(1, n) is 1' for mutant in _mutants(*_EQUAL)})
    nothing = _FIX.replace('return x + max(1, 0)', 'return None')
    (gym / 'controls' / 'must_zero' / 'nothing.diff').write_text(nothing)
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    argv = ['deepgym', 'qa', str(gym), '--mutants', '--approve', '--by', 'Jane Doe']
    monkeypatch.setattr(sys, 'argv', argv)

    main()

    assert approval_check(gym).status == 'pass'
    approved = (gym / APPROVAL_FILE).read_text(encoding='utf-8')
    assert "2 more are marked as behaving like the reference, so they don't count." in approved
    assert approved.count('max(1, n) is 1') == 2
