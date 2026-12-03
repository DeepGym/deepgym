"""The checks QA runs on a single-turn environment's reference.

Every reference gets the runs and verdicts of :mod:`deepgym.qa.checks`. Its form adds
the rest: a diff must run the code it patches and a diff that changes nothing must earn
nothing, and a plain Python answer with a function or a class must be run.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

from deepgym.exceptions import VerifierError
from deepgym.models import Environment, RunResult
from deepgym.qa.checks import earns_nothing, single_turn_results, single_turn_verdicts
from deepgym.qa.patch_reference import (
    COPIED,
    answer_targets,
    patch_targets,
    ran_target,
    reference_execution,
    witnessing,
)
from deepgym.qa.report import QACheck
from deepgym.qa.unchanged import unchanged_fails
from deepgym.sandbox import error_result

if TYPE_CHECKING:
    from deepgym.core import DeepGym


def single_turn_checks(
    env: Environment, reference: str | None, dg: DeepGym, reruns: int
) -> list[QACheck]:
    """Check the reference, determinism, and that empty and stub solutions fail.

    The reference runs ``1 + reruns`` times; every run goes out in one parallel batch.

    Args:
        env: The single-turn environment.
        reference: Source of its reference solution, or None if it has none.
        dg: Client whose backend runs the verifier.
        reruns: Extra reference runs whose scores must match the first.

    Returns:
        reference_passes, deterministic, empty_fails and stub_fails, in that order. Then
        reference_execution for a diff, or for Python code with a function or class, and
        unchanged_fails for a diff.
        Without a reference, only reference_passes (failed) and empty_fails.
    """
    checks, _ = single_turn_checks_with_empty(env, reference, dg, reruns)
    return checks


def single_turn_checks_with_empty(
    env: Environment, reference: str | None, dg: DeepGym, reruns: int
) -> tuple[list[QACheck], RunResult]:
    """Return the checks and the actual empty run used for empty_fails."""
    checks, results = single_turn_checks_with_results(env, reference, dg, reruns)
    return checks, results[1 + reruns] if reference is not None else results[0]


def single_turn_checks_with_results(
    env: Environment, reference: str | None, dg: DeepGym, reruns: int
) -> tuple[list[QACheck], list[RunResult]]:
    """Grade each reference replay and retain the results for the QA and protocol checks."""
    if reference is None:
        (empty,) = dg.run_batch(env, ['']).results
        missing = QACheck(
            name='reference_passes', status='fail', details='no reference_solution.py found'
        )
        return [missing, earns_nothing('empty_fails', empty)], [empty]
    path = env.reference_solution_path
    if path is not None and path.suffix == '.diff':
        return _patch_checks(env, reference, dg, reruns)
    return _answer_checks(env, reference, dg, reruns)


def _patch_checks(
    env: Environment, reference: str, dg: DeepGym, reruns: int
) -> tuple[list[QACheck], list[RunResult]]:
    """A diff: its replays must run the patched code, and changing nothing must earn nothing."""
    answers = [reference] * (1 + reruns)
    positives = None
    try:
        targets = patch_targets(env, reference)
    except ValueError as exc:
        execution = QACheck(name='reference_execution', status='fail', details=str(exc))
    else:
        positives = dg.run_batch(env, answers).results
        execution = reference_execution(positives, targets, len(answers))
        if len(positives) != len(answers):
            # An incomplete batch cannot be mapped to its requested replays by position.
            positives = [error_result(VerifierError(execution.details)) for _ in answers]
    results = single_turn_results(env, reference, dg, reruns, positives)
    checks = single_turn_verdicts(results, reruns)
    return [*checks, execution, unchanged_fails(env, reference, dg)], results


def _answer_checks(
    env: Environment, reference: str, dg: DeepGym, reruns: int
) -> tuple[list[QACheck], list[RunResult]]:
    """A plain answer: when it is code, the verifier must run it on each reference run."""
    # The check reads the standard judge's receipts, which an env with its own runner lacks.
    python = env.language == 'python'
    witnessed = python and _is_code(reference) and not hasattr(env, 'run_with_deepgym')
    results = single_turn_results(witnessing(env) if witnessed else env, reference, dg, reruns)
    checks = single_turn_verdicts(results, reruns)
    if witnessed:
        runs, targets = 1 + reruns, answer_targets(reference)
        execution = reference_execution(results[:runs], targets, runs, patch=False)
        # The empty and stub answers hold no reference: what ran there is a copy of its own.
        if execution.passed and any(ran_target(result, targets) for result in results[runs:]):
            execution = QACheck(name='reference_execution', status='inconclusive', details=COPIED)
        checks.append(execution)
    return checks, results


def _is_code(reference: str) -> bool:
    """Whether *reference* is Python with a top-level function or class.

    A verifier has to run such an answer to grade it. Anything else may be data, or a
    script that QA cannot tell from data.
    """
    try:
        body = ast.parse(reference).body
    except SyntaxError:
        return False
    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for node in body
    )
