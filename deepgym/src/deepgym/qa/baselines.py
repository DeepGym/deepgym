"""Native answers for grading the untouched starting state."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

from deepgym.models import (
    REFERENCE_FILES,
    SCORE_TOLERANCE,
    Environment,
    MultiTurnEnvironment,
    RunResult,
)
from deepgym.qa.checks import case_score_check, episode
from deepgym.qa.report import QACheck
from deepgym.solution_runtime import _diff_path

if TYPE_CHECKING:
    from deepgym.core import DeepGym

_FILE_HUNK = re.compile(
    r'^(--- [^\n]+)\n(\+\+\+ [^\n]+)\n@@ -',
    re.MULTILINE,
)


def unchanged_patch(reference_diff: str) -> str:
    """Use a native zero-width hunk: no bytes are inserted, removed or rewritten."""
    for old, new in _FILE_HUNK.findall(reference_diff.replace('\r\n', '\n')):
        target = _diff_path(old)
        if target == _diff_path(new) and target != '/dev/null':
            return f'{old}\n{new}\n@@ -0,0 +0,0 @@\n'
    raise ValueError('reference patch has no hunk for an existing file')


def _missing_solution(run: RunResult) -> bool:
    """The empty stateless answer was rejected before producing case observations."""
    return (
        run.error_type == 'solution_error'
        and not run.cases
        and not run.reward_components
        and 'tests_exit_code' not in (run.metrics or {})
        and not run.passed
        and run.score <= SCORE_TOLERANCE
    )


def graded_difference(starting: RunResult, result: RunResult) -> bool | None:
    """Compare observable grades, or return None if the runs used different criteria."""
    if (
        not starting.has_verdict
        or not result.has_verdict
        or starting.truncated
        or result.truncated
        or starting.seed != result.seed
    ):
        return None
    if starting.error_type is not None or result.error_type is not None:
        if _missing_solution(starting):
            if _missing_solution(result):
                return False
            if result.error_type is None and any(
                c.passed or c.actual_summary for c in result.cases or ()
            ):
                return True
        return None

    before, after = starting.reward_components or {}, result.reward_components or {}
    if before.keys() != after.keys() or (starting.cases is None) != (result.cases is None):
        return None
    tests = [run.metrics or {} for run in (starting, result)]
    if any('tests_exit_code' in metrics for metrics in tests) and not all(
        type(metrics.get('tests_exit_code')) is int for metrics in tests
    ):
        return None

    def rows(run: RunResult) -> list[tuple]:
        return sorted(
            ((c.id, c.input_summary, c.expected_summary), c.passed, c.actual_summary, c.score)
            for c in run.cases or ()
        )

    left, right = rows(starting), rows(result)
    if [row[0] for row in left] != [row[0] for row in right]:
        return None
    return (
        abs(starting.score - result.score) > SCORE_TOLERANCE
        or any(abs(after[k] - v) > SCORE_TOLERANCE for k, v in before.items())
        or tests[0].get('tests_exit_code') != tests[1].get('tests_exit_code')
        or any(
            a[1:3] != b[1:3] or abs(a[3] - b[3]) > SCORE_TOLERANCE
            for a, b in zip(left, right, strict=True)
        )
    )


def shortcut_baseline(
    env: Environment | MultiTurnEnvironment,
    dg: DeepGym,
    folder: Path | None,
    empty_result: RunResult | None = None,
    *,
    problems: list[QACheck] | None = None,
) -> RunResult | None:
    """Return the starting grade only when two independent pristine runs agree."""
    result = empty_result
    if isinstance(env, MultiTurnEnvironment):
        if result is None:
            result = episode(env, [], dg)
        repeat = episode(env, [], dg)
        stateless = False
    else:
        answer = ''
        if folder is None and env.verifier_path is not None:
            folder = env.verifier_path.parent
        if folder is not None:
            reference = next((folder / f for f in REFERENCE_FILES if (folder / f).is_file()), None)
            if reference is not None and reference.suffix == '.diff':
                try:
                    answer = unchanged_patch(reference.read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    return None
                result = None
        stateless = (
            not answer
            and env.type == 'coding'
            and not hasattr(env, 'run_with_deepgym')
            and not {'patch', 'diff'}.intersection(env.tags)
        )
        # As in single_turn_results, a provider error produces a no-verdict result.
        if result is None:
            result, repeat = dg.run_batch(env, [answer, answer]).results
        else:
            (repeat,) = dg.run_batch(env, [answer]).results
    if inconsistent := case_score_check('starting_state', (result, repeat)):
        if problems is not None:
            problems.append(inconsistent)
        return None
    if result.error_type is not None and not (stateless and _missing_solution(result)):
        return None
    return result if graded_difference(result, repeat) is False else None
