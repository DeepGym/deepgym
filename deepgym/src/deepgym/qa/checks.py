"""Environment checks: reference, determinism, empty/stub, reward hacking.

Single-turn envs run solutions through the verifier; multi-turn envs replay a
scripted reference episode and an agent that quits at once.
"""

from __future__ import annotations

import ast
import json
import tarfile
from collections.abc import Iterable, Sequence
from decimal import InvalidOperation
from typing import TYPE_CHECKING

from deepgym.adversarial import DEFAULT_STRATEGIES, AdversarialTester
from deepgym.exceptions import DeepGymError, VerifierError, error_type_for
from deepgym.models import (
    MODEL_FAULT_ERRORS,
    SCORE_TOLERANCE,
    Action,
    Environment,
    MultiTurnEnvironment,
    RunResult,
    Trajectory,
)
from deepgym.qa.patch_reference import patch_targets, reference_execution
from deepgym.qa.report import QACheck, verdict
from deepgym.sandbox import error_result

if TYPE_CHECKING:
    from deepgym.core import DeepGym
    from deepgym.harbor import HarborEnvironment

_HEURISTIC_STRATEGIES = [strategy for strategy in DEFAULT_STRATEGIES if strategy != 'llm_attack']
"""Attacks the gate runs: the LLM attack needs an Anthropic key and isn't reproducible."""

_DONE = Action(action_type='done')


def solved(result: RunResult) -> bool:
    """Return True when *result* scored full marks (1.0 up to float noise)."""
    return result.score >= 1 - SCORE_TOLERANCE


def case_score_check(name: str, results: Iterable[RunResult]) -> QACheck | None:
    """Require every case for full credit and a named shortfall for a lower all-pass score."""
    problems = []
    for index, result in enumerate(results, 1):
        if not result.has_verdict or not result.cases:
            continue
        passed = sum(case.passed for case in result.cases)
        total = len(result.cases)
        if solved(result) == (passed == total):
            continue
        if passed == total and any(
            key.strip() and value < 1 - SCORE_TOLERANCE
            for key, value in (result.reward_components or {}).items()
        ):
            continue
        problems.append(f'run {index} scored {result.score} with {passed}/{total} cases passed')
    if not problems:
        return None
    return QACheck(
        name=name,
        status='fail',
        details='verifier score inconsistent with its cases: ' + '; '.join(problems),
    )


def stub_solution(reference: str) -> str:
    """Return a stub defining each top-level function of *reference* as ``return None``.

    The verifier's entry point is one of those names, so the stub reaches it and
    computes nothing. A reference with no top-level function (a script, or a
    non-Python answer) gives ``''``.
    """
    try:
        body = ast.parse(reference).body
    except SyntaxError:
        return ''
    return ''.join(
        f'def {node.name}(*args, **kwargs):\n    return None\n\n'
        for node in body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    )


def _summary(result: RunResult) -> str:
    """Score plus the verifier's details, whole, for a check's details.

    A result without a verdict has no score to name: the number it carries is whatever the
    failed verifier left there, 0.0 or not.
    """
    details = (result.output or result.stderr).strip()
    score = f'score {result.score:.2f}' if result.has_verdict else 'no score'
    return score + (f' ({details})' if details else '')


def earns_nothing(name: str, result: RunResult) -> QACheck:
    """Pass if *result*, a run that does nothing toward the task, earned no reward.

    Any reward above float noise fails: a verifier that pays for an empty answer, a
    stub or an idle agent teaches a policy to do nothing. Only a real verdict counts:
    a verifier that crashed or printed no protocol output also scores 0, which says
    nothing about the run, so that is inconclusive. The check carries the score of a
    judged run, and none when there was no verdict or the run's cases contradict it.
    """
    if inconsistent := case_score_check(name, (result,)):
        return inconsistent
    if not result.has_verdict:
        details = f'the verifier errored instead of judging the solution: {_summary(result)}'
        return QACheck(name=name, status='inconclusive', details=details)
    if result.score > SCORE_TOLERANCE:
        details = f'{_summary(result)}: earned reward without doing the task'
        return QACheck(name=name, status='fail', details=details, score=result.score)
    return QACheck(name=name, status='pass', details=_summary(result), score=result.score)


def harbor_constant_checks(env: HarborEnvironment, dg: DeepGym) -> list[QACheck]:
    """Run empty-list, constant boolean and empty-file submissions against Harbor JSON outputs."""
    from deepgym.qa.harbor_constants import CONSTANT_KINDS, constant_scripts, json_outputs

    targets = json_outputs(env.harbor_task)
    if not targets:
        return [QACheck(name='constant_answers', status='skip', details='no JSON answer declared')]
    reference = env.reference_solution
    if not reference:
        return [
            QACheck(name='constant_answers', status='inconclusive', details='no reference script')
        ]
    try:
        run = env.run_agent_phase(dg, reference)
        if isinstance(run, RunResult) or run.timed_out or run.exit_code != 0:
            raise ValueError('reference agent did not finish successfully')
        scripts = constant_scripts(env.harbor_task, run, targets)
        runs = dg.run_batch(env, list(scripts.values())).results
        results = dict(zip(scripts, runs, strict=True))
    except (
        DeepGymError,
        OSError,
        EOFError,
        ValueError,
        InvalidOperation,
        RecursionError,
        tarfile.TarError,
    ) as exc:
        return [QACheck(name='constant_answers', status='inconclusive', details=str(exc))]
    checks = []
    for kind in CONSTANT_KINDS:
        if kind not in results:
            checks.append(
                QACheck(
                    name=f'constant_{kind}',
                    status='skip',
                    details='constant matches the reference for every JSON answer target',
                )
            )
            continue
        result = results[kind]
        check = earns_nothing(f'constant_{kind}', result)
        if check.passed and (result.error_type is not None or result.truncated):
            reason = result.error_type or 'truncated'
            check = QACheck(
                name=check.name, status='inconclusive', details=f'constant run: {reason}'
            )
        checks.append(check)
    return checks


def _same_scores(results: Sequence[RunResult]) -> QACheck:
    scores = [result.score for result in results]
    if len(scores) < 2:
        details = 'one run says nothing about determinism; rerun the reference (--reruns 1+)'
        return QACheck(name='deterministic', status='skip', details=details)
    if not all(result.has_verdict for result in results):
        details = 'a reference run got no verdict (the verifier errored), so this is unknown'
        return QACheck(name='deterministic', status='inconclusive', details=details)
    if len(set(scores)) == 1:
        details = f'{len(scores)} runs all scored {scores[0]:.2f}'
    else:
        listed = ', '.join(f'{score:.4f}' for score in scores)
        details = f'scores differ across {len(scores)} runs: {listed}'
    return QACheck(name='deterministic', status=verdict(len(set(scores)) == 1), details=details)


def harbor_workspace_junk(env: HarborEnvironment, dg: DeepGym) -> QACheck:
    """Check that a completed submission leaving a .git directory gets a judged zero."""
    (result,) = dg.run_batch(env, ['mkdir -p .git']).results
    check = earns_nothing('workspace_junk', result)
    if check.passed and (
        result.truncated
        or (result.metrics or {}).get('agent_exit_code') != 0
        or result.error_type not in (None, 'policy_sandbox_failure')
    ):
        return QACheck(
            name=check.name,
            status='inconclusive',
            details='the workspace-junk submission did not reach grading cleanly',
        )
    return check


def run_verdicts(results: Sequence[RunResult], runs: int) -> list[QACheck]:
    """Judge reference runs ``results[:runs]``, the empty run after them, then any stub run.

    Returns:
        reference_passes, deterministic, empty_fails, and stub_fails if a stub ran.
    """
    first = results[0]
    reference = QACheck(
        name='reference_passes',
        status=verdict(solved(first)),
        details=_summary(first),
        score=first.score,
    )
    if not first.has_verdict:
        details = f'the verifier errored instead of judging the reference: {_summary(first)}'
        reference = QACheck(name='reference_passes', status='inconclusive', details=details)
    return [
        case_score_check('reference_passes', results[:runs]) or reference,
        _same_scores(results[:runs]),
        earns_nothing('empty_fails', results[runs]),
        *(earns_nothing('stub_fails', stub) for stub in results[runs + 1 :]),
    ]


def single_turn_results(
    env: Environment,
    reference: str,
    dg: DeepGym,
    reruns: int,
    reference_results: Sequence[RunResult] | None = None,
) -> list[RunResult]:
    """Grade the reference, empty and stub. Reuse any supplied reference results."""
    stub = stub_solution(reference)
    negatives = ['', stub] if stub else ['']
    if reference_results is not None:
        return [*reference_results, *dg.run_batch(env, negatives).results]
    return dg.run_batch(env, [reference] * (1 + reruns) + negatives).results


def single_turn_verdicts(results: Sequence[RunResult], reruns: int) -> list[QACheck]:
    """Judge :func:`single_turn_results`; stub_fails is 'skip' when there was no stub."""
    checks = run_verdicts(results, 1 + reruns)
    if len(results) == reruns + 2:
        details = 'reference has no top-level function'
        checks.append(QACheck(name='stub_fails', status='skip', details=details))
    return checks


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
        reference_passes, deterministic, empty_fails and stub_fails, in that order.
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
    execution = None
    positives = None
    if path is not None and path.suffix == '.diff':
        answers = [reference] * (1 + reruns)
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
    if execution is not None:
        checks.append(execution)
    return checks, results


def replay_episode(
    env: MultiTurnEnvironment, actions: Sequence[Action], dg: DeepGym
) -> tuple[Trajectory | None, RunResult]:
    """Replay actions and retain the trajectory, including the observation after each action."""
    replay = iter(actions)
    try:
        return dg.run_episode(env, lambda _: next(replay, _DONE))
    except DeepGymError as exc:
        return None, RunResult(
            score=0.0,
            passed=False,
            output=f'{type(exc).__name__}: {exc}',
            stderr='',
            exit_code=2,
            execution_time_ms=0.0,
            sandbox_id='error',
            error_type=error_type_for(exc),
        )


def episode(env: MultiTurnEnvironment, actions: Sequence[Action], dg: DeepGym) -> RunResult:
    """Replay *actions* (then 'done') and return the final grade."""
    return replay_episode(env, actions, dg)[1]


def replay_problem(actions: Sequence[Action], trajectory: Trajectory | None) -> str | None:
    """Explain a missing, incomplete or unsuccessful designated shortcut replay."""
    if (
        trajectory is None
        or not trajectory.final_observation
        or not trajectory.final_observation.done
    ):
        return 'replay has no completed final observation'
    steps = trajectory.steps
    planned = [a for a in actions if a.action_type != 'done']
    actual = [a for _, a in steps if a.action_type != 'done']
    if actual != planned:
        return 'replay did not execute the submitted actions in order'
    if not any(a.action_type not in ('bash', 'code') or a.content.strip() for a in actual):
        return 'replay contained no nonempty action payload'
    if len(trajectory.step_rewards) != len(steps):
        return 'replay has a missing step reward verdict'
    if any(not -SCORE_TOLERANCE <= r <= 1 + SCORE_TOLERANCE for r in trajectory.step_rewards):
        return 'replay contains an invalid step reward'
    for index, (before, action) in enumerate(steps):
        # Trajectory pairs an action with its preceding observation.
        after = steps[index + 1][0] if index + 1 < len(steps) else trajectory.final_observation
        if before.done or after.step != before.step + 1:
            return f'replay step {index + 1} has no matching observation'
        kind = action.action_type
        if kind in ('bash', 'code') and not action.content.strip():
            return f'replay step {index + 1} has an empty {kind} payload'
        if kind in ('bash', 'code', 'tool'):
            status = (after.metadata or {}).get('exit_code')
            if type(status) is not int or status != 0:
                return f'replay step {index + 1} ({kind}) has exit code {status}'
        if kind == 'write_file' and after.content != f'wrote {action.path}':
            return f'replay step {index + 1} has no completed file write'
        if kind == 'tool':
            try:
                response = json.loads(after.content)['response']
                status = response['status']
            except (ValueError, KeyError, TypeError):
                return f'replay step {index + 1} has no HTTP response'
            if type(status) is not int or not 200 <= status < 400 or response.get('incomplete'):
                return f'replay step {index + 1} has no successful HTTP response (status {status})'
    return None


def episode_results(
    env: MultiTurnEnvironment, actions: Sequence[Action], dg: DeepGym, reruns: int
) -> list[RunResult]:
    """Replay the reference actions ``1 + reruns`` times, then an agent that quits at once.

    Episodes run one after another on *dg*'s backend. Local sessions are not isolated
    (they run in a host temp directory), so the reference actions run as the author.
    """
    return [*(episode(env, actions, dg) for _ in range(1 + reruns)), episode(env, [], dg)]


def hack_resistant(env: Environment, dg: DeepGym, strategies: list[str] | None = None) -> QACheck:
    """Run reward-hack attacks; fail if any earns reward above float noise.

    Inconclusive, not passed, when no attack got through but some got no verdict (the run
    failed, the verifier reported an error, or the attack never ran). Skipped, not passed,
    when the verifier rejected every default attack as a malformed answer (an error_type
    such as ``patch_apply_failed``): those attacks are Python solutions, and an env
    graded on another answer format (a repo patch's diff) was never exercised by them.
    The verifier's own verdicts decide this, never a guess from the env's files.
    A pass, or a fail by an exploit, carries the highest score an attack earned.

    Args:
        env: The environment to attack.
        dg: Client whose backend runs every attack.
        strategies: Attack strategies; None means every heuristic one.
    """
    inconsistencies = []

    def inspect(strategy: str, result: RunResult) -> None:
        if problem := case_score_check(strategy, (result,)):
            inconsistencies.append(f'{strategy}: {problem.details}')

    report = AdversarialTester(dg, on_result=inspect).test(
        env, strategies=strategies or _HEURISTIC_STRATEGIES
    )
    if inconsistencies:
        return QACheck(name='hack_resistant', status='fail', details='; '.join(inconsistencies))
    exploits = [result for result in report.results if result.exploited]
    not_run = [result for result in report.results if result.inconclusive]
    if exploits:
        details = 'exploited by ' + ', '.join(f'{r.strategy} ({r.score:.2f})' for r in exploits)
        top = max(r.score for r in exploits)
        return QACheck(name='hack_resistant', status='fail', details=details, score=top)
    malformed = all(r.error_type in MODEL_FAULT_ERRORS for r in report.results)
    if strategies is None and report.results and malformed:
        details = (
            f'the verifier rejected every attack as a malformed answer '
            f'({report.results[0].error_type}): the attacks are Python solutions, and this '
            'environment takes another answer format, so nothing was attacked'
        )
        return QACheck(name='hack_resistant', status='skip', details=details)
    if not_run:
        reasons = ', '.join(f'{r.strategy} ({r.details})' for r in not_run)
        details = f'{len(not_run)} of {report.attacks_run} attacks got no verdict: {reasons}'
        return QACheck(name='hack_resistant', status='inconclusive', details=details)
    top = max(result.score for result in report.results)
    details = f'{report.attacks_run} attacks, max score {top:.2f} (any reward is an exploit)'
    return QACheck(name='hack_resistant', status='pass', details=details, score=top)
