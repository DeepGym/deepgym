"""The code before a fix: a grader that pays it pays for doing nothing.

For a repo patch QA grades that code itself, from the files the patch starts from, and an episode
starts from it. An answer that is a function or a script holds the fixed code alone, so there the
gym ships the old version as a control.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import TYPE_CHECKING

from deepgym.models import Environment, MultiTurnEnvironment, RunResult
from deepgym.qa.baselines import error_only, graded_difference
from deepgym.qa.checks import earns_nothing
from deepgym.qa.evidence import error_line, printable
from deepgym.qa.new_names import asks_for, unnamed_names
from deepgym.qa.patch_reference import answer_targets, ran_target, witnessing
from deepgym.qa.report import QACheck, overall
from deepgym.qa.unchanged import UNCHANGED_CHECK

if TYPE_CHECKING:
    from deepgym.core import DeepGym

BEFORE_FIX = Path('controls', 'must_fail', 'before_fix.py')
"""Where a gym ships the version before the fix, in the form of the reference."""
_CUT_OFF = (
    r"No module named |attempted relative import|cannot import name |name '[^']+' is not defined"
)
"""What Python says in code that was cut off from the files around it."""
_RAISED = rf'{_CUT_OFF}|\b[A-Z]\w*(?:Error|Exception)\b'


def takes_old_code(env: Environment | MultiTurnEnvironment, folder: Path) -> bool:
    """Whether nothing but :data:`BEFORE_FIX` shows what the code of the gym in *folder* did
    before a fix."""
    single = isinstance(env, Environment) and env.language == 'python'
    return single and (folder / 'reference_solution.py').is_file()


def old_code_check(
    env: Environment | MultiTurnEnvironment,
    folder: Path,
    dg: DeepGym,
    runs: int = 1,
    reference: RunResult | None = None,
    empty: RunResult | None = None,
    witnessed: bool = False,
) -> QACheck | None:
    """Grade the old version the gym in *folder* ships, or None if it ships none.

    It must earn nothing in any run, where any other must_fail control may earn part of the
    credit. It may crash: a crash is what many a fix mends. One in every case shows nothing, nor
    does one over a name that only the fixed code has (see :mod:`deepgym.qa.new_names`). A file
    that only says why there was no code before is skipped with its words.

    Args:
        env: The environment, loaded from *folder*.
        folder: Its folder.
        dg: Client whose backend runs the verifier.
        runs: How often: a verifier may draw its cases.
        reference: A run of the reference, which shows what the verifier reports.
        empty: A run of the empty answer, which does nothing.
        witnessed: The judge runtime saw the reference run (the reference_execution check).
    """
    if not takes_old_code(env, folder):
        return None
    try:
        old = (folder / BEFORE_FIX).read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError):
        return None  # Not there, or the controls check says that nobody can read it.
    if not _has_code(old):
        words = ' '.join(line.lstrip('# ') for line in old.splitlines()).split()
        said = printable(' '.join(words))
        details = f'{BEFORE_FIX} holds no code, but this: {said}'
        return QACheck(name=UNCHANGED_CHECK, status='skip', details=details) if said else None
    results = dg.run_batch(witnessing(env) if witnessed else env, [old] * runs).results
    checks = [earns_nothing(UNCHANGED_CHECK, result) for result in results]
    status = overall(check.status for check in checks)
    check = next(check for check in checks if check.status == status)
    if not check.passed:
        return check
    fixed = env.reference_solution or ''
    names = unnamed_names({BEFORE_FIX.name: old}, {BEFORE_FIX.name: fixed}, env.task)
    why = next((asked for result in results if (asked := asks_for(result, names))), None)
    if why is None:
        # The runtime notes that a call of an answer returned, whatever the verifier reports. A
        # script it notes however that ended, the empty answer too.
        calls = witnessed and not (empty and ran_target(empty, answer_targets('')))
        if any(
            ran_target(result, answer_targets(old)) and not _raised_throughout(result)
            if calls and not result.truncated
            else _shows_something(result, reference, empty)
            for result in results
        ):
            return check
        why = _how_to_show_it(results[0])
    return QACheck(name=UNCHANGED_CHECK, status='inconclusive', details=why, reason=why)


def _how_to_show_it(run: RunResult) -> str:
    """What the old code ended in, and what to do so that a case shows what it does."""
    error = error_line(next((c.error for c in run.cases or () if c.error), run.output))
    return (
        f'No case shows what the old code in {BEFORE_FIX} does. It ended with "{error}". Make that '
        'file run by itself: copy into it what it imports, or cut it to the functions that the '
        'reference has. If the bug breaks every case, add a case to the verifier that worked '
        'before the fix. If nothing worked before, leave only a comment in the file that says so'
    )


def _shows_something(run: RunResult, reference: RunResult | None, empty: RunResult | None) -> bool:
    """Whether a case of *run* says what the answer did. Of one that did not load, verifiers
    report an error, cases that all end as those of the *empty* answer do, or a plain 0 without
    the cases that they report for the *reference*."""
    if not run.cases:
        return not (run.error_type or (reference and reference.cases))
    if empty and graded_difference(_untyped(empty), _untyped(run)) is False:
        return False
    # What a verifier reports as the output of code that ended before it had one.
    nothing = ('', "''", '""', 'None') if run.error_type else ('',)
    return any(c.passed or not c.error or c.actual_summary not in nothing for c in run.cases)


def _raised_throughout(run: RunResult) -> bool:
    """Whether each case of *run* ended in an exception of the answer's though a call returned: its
    class was made, say, and then each method raised. A verifier may write a wrong type that it got
    into the error too, so one without an ``error_type`` has to say that the code was cut off."""
    raised = re.compile(_RAISED if run.error_type else _CUT_OFF)
    return bool(run.cases) and all(
        error_only(case) and raised.search(case.error or '') for case in run.cases
    )


def _untyped(run: RunResult) -> RunResult:
    """*run* without its ``error_type``, to compare what its cases show alone."""
    return run.model_copy(update={'error_type': None})


def _has_code(source: str) -> bool:
    """Whether Python *source* holds more than comments and strings that stand alone. What does
    not parse is code too."""
    try:
        body = ast.parse(source).body
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return True
    return any(
        not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)) for node in body
    )
