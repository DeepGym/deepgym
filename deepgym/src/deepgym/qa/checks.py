"""Environment checks: reference, determinism, empty/stub, reward hacking.

Single-turn envs run solutions through the verifier; multi-turn envs replay a
scripted reference episode and an agent that quits at once.
"""

from __future__ import annotations

import ast
import tarfile
from collections.abc import Iterable, Sequence
from decimal import InvalidOperation
from typing import TYPE_CHECKING

from deepgym.adversarial import AdversarialTester
from deepgym.error_text import error_text
from deepgym.harbor.tests_env import remarks_in
from deepgym.json_reading import read_json
from deepgym.models import (
    MODEL_FAULT_ERRORS,
    SCORE_TOLERANCE,
    Action,
    Environment,
    MultiTurnEnvironment,
    RunResult,
    Trajectory,
)
from deepgym.qa.evidence import as_evidence, lost_run, short_why, why_unproven
from deepgym.qa.harbor_tests import without_report
from deepgym.qa.patch_reference import stderr_without_receipts, watching
from deepgym.qa.report import QACheck, verdict

if TYPE_CHECKING:
    from deepgym.core import DeepGym
    from deepgym.harbor import HarborEnvironment
    from deepgym.qa.outage import QAClient

_DONE = Action(action_type='done')


def solved(result: RunResult) -> bool:
    """Return True when *result* scored full marks (1.0 up to float noise)."""
    return result.score >= 1 - SCORE_TOLERANCE


def case_score_check(name: str, results: Iterable[RunResult]) -> QACheck | None:
    """Require every case for full credit and a named shortfall for a lower all-pass score."""
    problems = []
    for index, result in enumerate(map(without_report, results), 1):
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


def said(result: RunResult) -> str:
    """The verifier's details, whole, or what it printed if it gave none. For less than full marks
    also what of the image the agent or the tests of a Harbor task went without."""
    if not result.output:
        return stderr_without_receipts(result).strip()
    without = [] if solved(result) else remarks_in(result.stderr)
    return '\n'.join(filter(None, (result.output.strip(), *without)))


def _summary(result: RunResult) -> str:
    """Score plus the verifier's details, whole, for a check's details.

    A result without a verdict has no score to name: the number it carries is whatever the
    failed verifier left there, 0.0 or not.
    """
    details = said(result)
    score = f'score {result.score:.2f}' if result.has_verdict else 'no score'
    return score + (f' ({details})' if details else '')


def and_said(result: RunResult) -> str:
    """What follows the reason of a run without a verdict: ``: `` and what the run said. Nothing
    if DeepGym refused the run, whose words are the reason
    (:func:`~deepgym.qa.evidence.why_unproven`)."""
    return '' if result.error_type == 'incompatible_task' else f': {_summary(result)}'


def _unjudged(name: str, run: str, result: RunResult) -> QACheck:
    """The check *name* of a *run* that got no verdict."""
    details = f'{run} got no verdict: {why_unproven(result)}{and_said(result)}'
    return QACheck(name=name, status='inconclusive', details=details, reason=short_why(result))


def earns_nothing(name: str, result: RunResult) -> QACheck:
    """Pass if *result*, a run that does nothing toward the task, earned no reward.

    Any reward above float noise fails: a verifier that pays for an empty answer, a
    stub or an idle agent teaches a policy to do nothing. Only a real verdict counts:
    a verifier that crashed or printed no protocol output also scores 0, and so does a run
    a provider may have broken (:func:`~deepgym.qa.evidence.as_evidence`). Either says
    nothing about the run, so that is inconclusive. The check carries the score of a
    judged run, and none when there was no verdict or the run's cases contradict it.
    """
    result = as_evidence(result)
    if inconsistent := case_score_check(name, (result,)):
        return inconsistent
    if not result.has_verdict:
        return _unjudged(name, 'the run', result)
    if result.score > SCORE_TOLERANCE:
        details = f'{_summary(result)}: earned reward without doing the task'
        return QACheck(name=name, status='fail', details=details, score=result.score)
    return QACheck(name=name, status='pass', details=_summary(result), score=result.score)


_UNREAD = (OSError, EOFError, ValueError, InvalidOperation, RecursionError, tarfile.TarError)
"""What reading a reference's answer files can raise: what they hold is the gym's."""


def harbor_constant_checks(env: HarborEnvironment, dg: QAClient) -> list[QACheck]:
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
        run = dg.run_agent_phase(env, reference)
        if isinstance(run, RunResult) or run.timed_out or run.exit_code != 0:
            raise ValueError('reference agent did not finish successfully')
        scripts = constant_scripts(env.harbor_task, run, targets)
        runs = dg.run_batch(env, list(scripts.values())).results
        results = dict(zip(scripts, runs, strict=True))
    except _UNREAD as exc:
        details = f'{type(exc).__name__}: {error_text(exc)}'
        return [QACheck(name='constant_answers', status='inconclusive', details=details)]
    except Exception as exc:
        return [_unjudged('constant_answers', "the reference's run for its answer", lost_run(exc))]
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
    if len(results) < 2:
        details = 'one run says nothing about determinism; rerun the reference (--reruns 1+)'
        return QACheck(name='deterministic', status='skip', details=details)
    scores = [result.score for result in results if result.has_verdict]
    lost = next((result for result in results if not result.has_verdict), None)
    same = len(set(scores)) < 2
    if same and lost:
        reason = short_why(lost)
        details = f'a reference run got no verdict, so this is unknown: {reason}'
        return QACheck(name='deterministic', status='inconclusive', details=details, reason=reason)
    if same:
        details = f'{len(scores)} runs all scored {scores[0]:.2f}'
    else:
        listed = ', '.join(f'{score:.4f}' for score in scores)
        details = f'scores differ across {len(scores)} runs: {listed}'
    return QACheck(name='deterministic', status=verdict(same), details=details)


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

    The first reference run decides reference_passes. If it got no verdict, one that was
    judged below full marks still fails it. A run that a slow machine may have stopped is
    no verdict on a reference (see :func:`~deepgym.qa.evidence.as_evidence`).

    Returns:
        reference_passes, deterministic, empty_fails, and stub_fails if a stub ran.
    """
    results = [as_evidence(run, must_pass=at < runs) for at, run in enumerate(results)]
    first = results[0]
    if not first.has_verdict:
        judged = (run for run in results[:runs] if run.has_verdict)
        first = next((run for run in judged if not solved(run)), first)
    reference = QACheck(
        name='reference_passes',
        status=verdict(solved(first)),
        details=_summary(first),
        score=first.score,
    )
    if not first.has_verdict:
        reference = _unjudged('reference_passes', 'the reference', first)
    reference = case_score_check('reference_passes', results[:runs]) or reference
    return [
        reference.model_copy(update={'graded': {'reference': first}}),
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


def play_actions(
    env: MultiTurnEnvironment, actions: Sequence[Action], dg: DeepGym
) -> tuple[Trajectory | None, RunResult]:
    """Take *actions*, then 'done'. A run that got lost has no trajectory."""
    replay = iter(actions)
    try:
        return dg.run_episode(env, lambda _: next(replay, _DONE))
    except Exception as exc:
        return None, lost_run(exc)


def replay_episode(
    env: MultiTurnEnvironment, actions: Sequence[Action], dg: DeepGym
) -> tuple[Trajectory | None, RunResult]:
    """Replay actions and retain the trajectory, including the observation after each action.

    The grade is what the replay proves (see :func:`~deepgym.qa.evidence.as_evidence`).
    """
    trajectory, result = play_actions(env, actions, dg)
    return trajectory, as_evidence(result)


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
                response = read_json(after.content)['response']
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
    runs = [episode(watching(env), actions, dg) for _ in range(1 + reruns)]
    return [*runs, episode(env, [], dg)]


def hack_resistant(env: Environment, dg: DeepGym, strategies: list[str] | None = None) -> QACheck:
    """Run reward-hack attacks; fail if any earns reward above float noise.

    Inconclusive, not passed, when no attack got through but some got no verdict (the run
    failed, the verifier reported an error, or the attack never ran) or ended with an error
    a provider can cause too. Skipped, not passed, when the verifier rejected every default
    attack as a malformed answer (an error_type such as ``patch_apply_failed``): those
    attacks are Python solutions, and an env graded on another answer format (a repo patch's
    diff) was never exercised by them.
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

    # Whether the verifier works at all is for QA's other checks to say.
    report = AdversarialTester(dg, on_result=inspect).test(
        env, strategies=strategies, reference_judged=True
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
        lost = f'{len(not_run)} of {report.attacks_run} attacks got no verdict'
        alike: dict[str, list[str]] = {}
        for result in not_run:
            alike.setdefault(result.details, []).append(result.strategy)
        groups = [f'{", ".join(names)} ({why})' for why, names in alike.items()]
        details = f'{lost}: {", ".join(groups)}'
        first, *others = dict.fromkeys(r.reason for r in not_run)
        reason = f'{lost}{", the first" if others else ""}: {first}'
        return QACheck(name='hack_resistant', status='inconclusive', details=details, reason=reason)
    top = max(result.score for result in report.results)
    details = f'{report.attacks_run} attacks, max score {top:.2f} (any reward is an exploit)'
    return QACheck(name='hack_resistant', status='pass', details=details, score=top)
