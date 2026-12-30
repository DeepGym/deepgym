"""Run every quality check on one environment and collect the verdict."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from deepgym.computer_use import desktop_requirement
from deepgym.harbor.environment import HarborEnvironment
from deepgym.integrations.zai import ZaiChatClient
from deepgym.models import REFERENCE_ACTIONS, Environment, MultiTurnEnvironment, RunResult
from deepgym.qa.agents import do_everything, no_room, random_agent
from deepgym.qa.answer_inputs import Watch
from deepgym.qa.answers import answers_check
from deepgym.qa.artifact_checks import artifact_episode_check
from deepgym.qa.artifact_mutants import json_mutants
from deepgym.qa.checks import (
    earns_nothing,
    episode,
    episode_results,
    hack_resistant,
    harbor_constant_checks,
    harbor_workspace_junk,
    run_verdicts,
    solved,
)
from deepgym.qa.control_files import Control, harbor_canary_paths, read_controls
from deepgym.qa.controls import controls_check
from deepgym.qa.difficulty import difficulty_check
from deepgym.qa.early_exit import early_exit_check
from deepgym.qa.episode_mutants import coding_episode, episode_code_checks
from deepgym.qa.evidence import reference_judged
from deepgym.qa.mutants import mutation_check
from deepgym.qa.old_code import old_code_check
from deepgym.qa.outage import QAClient
from deepgym.qa.patch_mutants import patch_mutation_check
from deepgym.qa.protocol import answer_protocol_check, protocol_check
from deepgym.qa.reach import wrong_place
from deepgym.qa.report import DIFFICULTY_CHECK, SKIPPED, QACheck, QAReport
from deepgym.qa.single_turn import single_turn_checks_with_results
from deepgym.registry import (
    UnknownEnvironmentError,
    environment_dir,
    load_environment,
    load_environment_dir,
)

if TYPE_CHECKING:
    from deepgym.core import DeepGym


class QAOptions(BaseModel):
    """How hard run_qa tries, and which optional checks it adds."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    reruns: int = Field(default=3, ge=0)
    """Extra reference runs for the determinism check."""
    client: ZaiChatClient | None = None
    """Model chat client for the difficulty probe; None skips it."""
    samples: int = Field(default=8, ge=2)
    """Completions to sample for the difficulty probe."""
    mutants: bool = False
    """Add the mutation check (see :mod:`deepgym.qa.mutants`)."""
    answers: tuple[Path, ...] = ()
    """Folders of answers that somebody wrote without seeing the verifier: add the check of them
    (see :mod:`deepgym.qa.answers`)."""
    watch: Watch = nullcontext
    """Told of what can take many minutes: the inputs of those answers."""


def reference_mutation_check(env: Environment, dg: DeepGym) -> QACheck:
    """Mutate a native patch's fixed files, or a single-turn answer: Python code or JSON data."""
    path = env.reference_solution_path
    if path is not None and path.suffix == '.diff':
        return patch_mutation_check(env, dg)
    reference = (env.reference_solution if env.language == 'python' else '') or ''
    data = json_mutants(reference)
    # ponytail: every mutant of a JSON answer is in memory at once, each as long as the
    # answer. Grade them in batches if one answer holds thousands of values.
    return mutation_check(env, reference, dg, None if data is None else list(data))


def run_qa(target: str | Path, dg: DeepGym, options: QAOptions | None = None) -> QAReport:
    """Quality-gate one registered environment, or the environment folder *target*.

    Multi-turn and computer-use envs with a reference_actions.json replay it and
    run scripted agents (one that quits at once, one that does everything, one that
    acts at random), each of which must earn nothing. Without one, or for a
    computer-use env on a backend without its desktop, and for benchmark-backed envs
    such as swebench_pro (they score through their own runner), the report has a
    single 'skipped' check with status 'skip': neither a pass nor a failure.
    Self-contained patch tasks such as mimo_code have no reference patch, so they
    only get the patch-tampering attacks. Harbor tasks with a solution/solve.sh
    are checked with it as the reference; their mutants_killed check is 'skip',
    because mutants are Python solutions and prove nothing about a bash runner, and
    hack_resistant tries answers that end the test run early: it fails if one earns
    more for that and is 'skip' if not. Harbor QA also replays shipped canaries,
    grades workspace junk and checks constant JSON answers. With canaries but no
    reference the gate can detect a rewarded shortcut and reports missing reference
    evidence. A Python env whose verifier rejects every attack as a malformed
    answer (a repo-patch env, which takes diffs) gets hack_resistant 'skip' too. A
    skipped check counts neither way and is listed in the report's ``not_run``. An
    environment that skips hack_resistant needs a native must_zero control for a pass.
    An environment that fails to load gets a failed 'load' check. If the sandbox provider does
    not work, nothing else is run (see :class:`~deepgym.qa.outage.QAClient`), and the report has
    an ``outage`` if only that kept QA from deciding.

    Args:
        target: Registered environment name, e.g. 'oss_python_fixes/range_equality', or a
            folder Path.
        dg: Client whose backend runs every verifier run, attacks included.
        options: Reruns, difficulty probe and mutation testing; defaults if None.

    Returns:
        The environment's QAReport, named after the folder for a Path.

    Example:
        >>> run_qa(Path('my_gym'), DeepGym(mode='local')).passed  # from deepgym new
        True
    """
    options = options or QAOptions()
    label = target.resolve().name if isinstance(target, Path) else target
    try:
        env = load_environment_dir(target) if isinstance(target, Path) else load_environment(target)
    except (ValueError, OSError) as exc:
        # Nothing is judged where there is no gym, as when the folder of a registered one is gone.
        status = 'inconclusive' if isinstance(exc, UnknownEnvironmentError) else 'fail'
        return QAReport.from_run(label, [QACheck(name='load', status=status, details=str(exc))])
    client = dg if isinstance(dg, QAClient) else QAClient(dg)
    report = _judge(env, label, target, client, options)
    if options.answers:
        controls = _controls(target)
        answers = answers_check(env, options.answers, client, controls, options.watch)
        report = QAReport.from_run(label, [*report.checks, answers])
    return client.noted(report)


def _controls(target: str | Path) -> list[Control]:
    """The controls in the folder of *target*. None if one cannot be read, which the check of them
    says."""
    folder = target if isinstance(target, Path) else environment_dir(target)
    try:
        return read_controls(folder)[0] if folder else []
    except ValueError:
        return []


def _judge(
    env: Environment | MultiTurnEnvironment,
    label: str,
    target: str | Path,
    dg: QAClient,
    options: QAOptions,
) -> QAReport:
    """Run the checks that apply to *env*, *target* loaded."""
    if isinstance(env, MultiTurnEnvironment):
        if env.reference_actions is None:
            return _skipped(label, f'multi-turn env without {REFERENCE_ACTIONS} needs an agent')
        if flags := desktop_requirement(env, dg.backend):
            return _skipped(label, f'computer-use env needs {flags} for its desktop')
        checks, results = _multi_turn_checks(env, dg, options)
        checks.append(protocol_check(results))
        runs = 1 + options.reruns
        checks = _with_controls(checks, target, env, dg, options, results[:runs], results[runs])
        return QAReport.from_run(label, checks)
    # The tests core.run_batch and core.run use to route a run to a benchmark runner. One
    # with a reference solution of its own (a Harbor task's solve.sh) is still checkable.
    reference = env.reference_solution
    if hasattr(env, 'prepare_batch_requests') or (
        hasattr(env, 'run_with_deepgym') and reference is None
    ):
        if isinstance(env, HarborEnvironment):
            missing = QACheck(
                name='reference_passes',
                status='inconclusive',
                details='Harbor task has no solution/solve.sh',
            )
            try:
                canaries = harbor_canary_paths(env.harbor_task.path)
            except (OSError, ValueError) as exc:
                broken = QACheck(name='controls', status='fail', details=str(exc))
                return QAReport.from_run(label, [missing, broken])
            if canaries:
                return QAReport.from_run(label, _with_controls([missing], target, env, dg, options))
            why = 'it has no solution/solve.sh, so QA has no right answer to check its tests with'
            skipped = QACheck(name=SKIPPED, status='skip', details=f'{why}; add one')
            return QAReport.from_run(label, [skipped])
        # A self-contained patch task (e.g. mimo_code) has no reference patch to check,
        # but its runner must still refuse diffs that add test infrastructure.
        if 'patch' in env.tags and not hasattr(env, 'prepare_batch_requests'):
            checks = [hack_resistant(env, dg, ['patch_tampering'])]
            return QAReport.from_run(label, _with_controls(checks, target, env, dg, options))
        return _skipped(label, 'benchmark-backed env scores through its own runner')

    checks, results = single_turn_checks_with_results(env, reference, dg, options.reruns)
    if wrong_place(checks):
        return QAReport.from_run(label, checks)
    # A Harbor task's tests write a reward and print anything. Without a reference none is judged.
    if reference is not None and not isinstance(env, HarborEnvironment):
        checks.append(answer_protocol_check(env, checks, results))
    runs = 0 if reference is None else 1 + options.reruns
    # The heuristic attacks and the mutants are Python solutions. A runner for another
    # language (a Harbor task's bash) would reject them for the wrong reason, so both
    # are skipped there, and a Harbor task gets two shortcuts of its own; for a Python
    # env, the attacks' own verdicts decide (see hack_resistant), so QA never classifies
    # an env differently from how it is graded.
    python = env.language == 'python'
    if python:
        checks.append(hack_resistant(env, dg))
    elif isinstance(env, HarborEnvironment):
        checks.append(early_exit_check(env, dg))
    else:
        details = f'the attacks are Python solutions; this environment runs {env.language}'
        checks.append(QACheck(name='hack_resistant', status='skip', details=details))
    checks = _with_controls(checks, target, env, dg, options, results[:runs], results[runs])
    if options.mutants:
        checks.append(reference_mutation_check(env, dg))
    if options.client is not None and not dg.stopped:  # the model's answers cost money
        checks.append(difficulty_check(env, dg, options.client, options.samples))
    return QAReport.from_run(label, checks)


def _multi_turn_checks(
    env: MultiTurnEnvironment, dg: DeepGym, options: QAOptions
) -> tuple[list[QACheck], list[RunResult]]:
    """Replay the reference episode, then scripted agents that must earn nothing. Return the
    checks, and the results of the reference's runs and then of the empty episode.

    empty_fails is an agent that quits at once, busy_fails one that uses every
    allowed action in turn and random_fails one that acts at random (seeded), the last
    two for a fixed number of actions (see :mod:`deepgym.qa.agents`) without working
    on the task. With mutants, an episode that writes code has that code mutated, and
    any other has the data files it writes.
    """
    actions = env.reference_actions or []
    runs = 1 + options.reruns
    results = episode_results(env, actions, dg, options.reruns)
    checks = run_verdicts(results, runs)
    if reason := no_room(env):
        checks += [
            QACheck(name=name, status='inconclusive', details=reason)
            for name in ('busy_fails', 'random_fails')
        ]
    else:
        checks.append(earns_nothing('busy_fails', episode(env, do_everything(env), dg)))
        checks.append(earns_nothing('random_fails', episode(env, random_agent(env), dg)))
    # Named as skipped, so the report's not_run says what this evidence leaves out.
    skipped = {
        'stub_fails': 'a multi-turn reference is a list of actions; there is no stub',
        'hack_resistant': 'the attacks are single-turn Python solutions; this env needs an agent',
    }
    if coding_episode(env, require_known_output=options.mutants):
        checks.extend(
            episode_code_checks(env, dg, results[:runs], runs, run_mutants=options.mutants)
        )
    elif options.mutants:
        checks.append(artifact_episode_check(env, dg, results[0]))
    if options.client is not None:
        skipped[DIFFICULTY_CHECK] = 'the probe samples single-turn answers; this env needs an agent'
    checks += [QACheck(name=name, status='skip', details=why) for name, why in skipped.items()]
    return checks, results


def _with_controls(
    checks: list[QACheck],
    target: str | Path,
    env: Environment | MultiTurnEnvironment,
    dg: DeepGym,
    options: QAOptions,
    references: Sequence[RunResult] = (),
    empty_result: RunResult | None = None,
) -> list[QACheck]:
    """Run native controls and require a negative example when heuristic attacks were skipped.
    The code before a fix is one too, if the environment ships it.

    *references* are the results of the reference's runs, if it has any.
    """
    folder = target if isinstance(target, Path) else environment_dir(target)
    if isinstance(env, HarborEnvironment):
        checks.append(harbor_workspace_junk(env, dg))
        if any(c.name == 'reference_passes' and c.passed for c in checks):
            checks.extend(harbor_constant_checks(env, dg))
        else:
            checks.append(
                QACheck(
                    name='constant_answers',
                    status='skip',
                    details='no passing reference for JSON answer shapes',
                )
            )
    # Nothing that QA tries clears a Harbor task, so it asks for the author's also if that was lost.
    unproven = ('skip', 'inconclusive') if isinstance(env, HarborEnvironment) else ('skip',)
    needs_shortcut = any(c.name == 'hack_resistant' and c.status in unproven for c in checks)
    check = controls_check(
        env,
        folder,
        dg,
        1 + options.reruns,
        needs_shortcut,
        empty_result=empty_result,
        reference_judged=reference_judged(references),
        reference=next((run for run in references if run.has_verdict and solved(run)), None),
    )
    witnessed = any(c.name == 'reference_execution' and c.passed for c in checks)
    reference = references[0] if references else None
    old_code = None
    if folder is not None:
        runs = 1 + options.reruns
        old_code = old_code_check(env, folder, dg, runs, reference, empty_result, witnessed)
    return [*checks, *filter(None, (check, old_code))]


def _skipped(name: str, reason: str) -> QAReport:
    """Return a skipped report whose only check says why *name* wasn't checked."""
    details = f'{reason}; the gate checks single-turn envs and replayable multi-turn ones'
    check = QACheck(name=SKIPPED, status='skip', details=details)
    return QAReport.from_run(name, [check])
