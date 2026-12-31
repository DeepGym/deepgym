"""Witness and mutate the implementations written by a multi-turn coding reference."""

from __future__ import annotations

import ast
from collections.abc import Sequence
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from deepgym.models import Action, MultiTurnEnvironment, RunResult, Trajectory
from deepgym.qa.checks import replay_problem, solved
from deepgym.qa.evidence import as_evidence
from deepgym.qa.file_changes import file_changes
from deepgym.qa.mutants import MUTATION_WORKERS, mutants, mutation_runner
from deepgym.qa.patch_mutants import ImplementationReplay, mutation_verdict
from deepgym.qa.patch_reference import reference_execution
from deepgym.qa.report import MUTANTS_CHECK, QACheck
from deepgym.solution_runtime import file_witness_id

if TYPE_CHECKING:
    from deepgym.qa.outage import QAClient

_CODE_SUFFIXES = {
    '.c',
    '.cpp',
    '.cs',
    '.go',
    '.h',
    '.java',
    '.js',
    '.jsx',
    '.kt',
    '.php',
    '.py',
    '.rb',
    '.rs',
    '.sh',
    '.swift',
    '.ts',
    '.tsx',
}


def coding_episode(env: MultiTurnEnvironment, *, require_known_output: bool = False) -> bool:
    """Reference writes identify coding tasks even when the author omits the domain."""
    if env.domain.casefold() in {'coding', 'software-engineering', 'programming'}:
        return True
    seen_output = False
    command = False
    for action in env.reference_actions or ():
        if action.action_type in ('code', 'bash', 'cli'):
            command = True
        if action.action_type not in ('write_file', 'code', 'bash', 'cli'):
            continue
        if 'deepgym_solution' in env.final_verifier_code or action.content.startswith('#!'):
            return True
        if action.action_type == 'write_file':
            try:
                body = ast.parse(action.content).body
            except (SyntaxError, ValueError):
                body = []
            if any(
                isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for n in body
            ):
                return True
        for change in file_changes(action):
            seen_output |= bool(PurePosixPath(change.path).suffix) and '$' not in change.path
            if PurePosixPath(change.path).suffix.lower() in _CODE_SUFFIXES:
                return True
    if command and any(PurePosixPath(path).suffix.lower() in _CODE_SUFFIXES for path in env.files):
        return True
    # An unclassified command may compute its output paths at run time. The builder
    # needs a concrete deliverable before treating it as a noncoding reference.
    return (
        require_known_output and command and not seen_output and env.domain.casefold() == 'agentic'
    )


def reference_writes(env: MultiTurnEnvironment) -> tuple[dict[str, int], list[str]]:
    """The final write index for each file the reference changes, and its other actions.

    A wait or a screenshot writes nothing. Any other action may write bytes that can't be
    pinned, so its type is returned, in the order the reference takes them.
    """
    writes: dict[str, int] = {}
    others: list[str] = []
    actions = env.reference_actions or []
    for index, action in enumerate(actions):
        if action.action_type == 'done':
            break
        if action.action_type in ('wait', 'screenshot'):
            continue
        if action.action_type != 'write_file' or action.path is None:
            others.append(action.action_type)
            continue
        writes[str(PurePosixPath(action.path))] = index
    changed = {p: i for p, i in writes.items() if actions[i].content != env.files.get(p)}
    return changed, others


def with_write(env: MultiTurnEnvironment, index: int, content: str) -> list[Action]:
    """The reference's actions with *content* in place of what the one at *index* writes."""
    altered = list(env.reference_actions or ())
    altered[index] = altered[index].model_copy(update={'content': content})
    return altered


def replay_mutants(
    env: MultiTurnEnvironment, plans: Sequence[Sequence[Action]], dg: QAClient
) -> list[tuple[Trajectory | None, RunResult]]:
    """Replay each of *plans* as :func:`~deepgym.qa.checks.replay_episode` does, several at once
    where each has a machine of its own."""
    played = dg.run_episodes(env, plans, MUTATION_WORKERS)
    return [(trajectory, as_evidence(result)) for trajectory, result in played]


def _written_implementations(env: MultiTurnEnvironment) -> dict[str, int]:
    """The final write index for each changed file, or raise if its bytes can't be pinned."""
    changed, others = reference_writes(env)
    if others:
        raise ValueError(f'Cannot establish the code written by {others[0]} action')
    if not changed:
        raise ValueError('No changed implementation in the reference writes')
    for path in changed:
        if PurePosixPath(path).suffix.lower() != '.py':
            raise ValueError(f'{path}: unsupported file type for execution and mutation checks')
    return changed


def episode_code_checks(
    env: MultiTurnEnvironment,
    dg: QAClient,
    references: Sequence[RunResult],
    runs: int,
    *,
    run_mutants: bool,
) -> list[QACheck]:
    """Check each target on every normal reference run, then replay single-file mutants."""
    actions = env.reference_actions or []
    try:
        writes = _written_implementations(env)
    except ValueError as exc:
        return [QACheck(name='reference_execution', status='inconclusive', details=str(exc))]
    for path, index in writes.items():
        target = file_witness_id(path, actions[index].content.encode())
        execution = reference_execution(references, {target}, runs)
        if not execution.passed:
            return [execution.model_copy(update={'details': f'{path}: {execution.details}'})]
    checks = [
        QACheck(
            name='reference_execution',
            status='pass',
            details=f'All {len(writes)} implementations ran on each of {runs} reference replays',
        )
    ]
    if run_mutants:
        checks.append(_mutation_check(env, dg, writes, references[0]))
    return checks


def _session_runner(dg: QAClient) -> QAClient | QACheck:
    """A confined single-turn judge does not confine a multi-turn local session."""
    if dg.backend == 'local':
        return QACheck(
            name=MUTANTS_CHECK,
            status='inconclusive',
            details='Local session actions and the verifier run on the host. '
            'Use an offline disposable sandbox for both grading and mutation replays.',
        )
    return mutation_runner(dg, MUTANTS_CHECK)


def unsolved(control: RunResult) -> QACheck | None:
    """The check that says no mutant can be judged, if the reference replay did not solve or
    got no verdict: the score it then carries is no grade."""
    if control.has_verdict and solved(control):
        return None
    details = 'Reference did not solve' if control.has_verdict else 'Reference got no verdict'
    return QACheck(name=MUTANTS_CHECK, status='inconclusive', details=details)


def _mutation_check(
    env: MultiTurnEnvironment, dg: QAClient, writes: dict[str, int], control: RunResult
) -> QACheck:
    if check := unsolved(control):
        return check
    runner = _session_runner(dg)
    if isinstance(runner, QACheck):
        return runner
    actions = env.reference_actions or []
    changed = []
    unknown = []
    for path, index in writes.items():
        original = actions[index]
        changes = mutants(original.content, changed_from=env.files.get(path, ''))
        if not changes:
            unknown.append(f'{path}: no supported implementation mutations')
        changed += [(path, change, with_write(env, index, change.source)) for change in changes]
    played = replay_mutants(env, [altered for _, _, altered in changed], runner)
    replays = [
        ImplementationReplay(
            f'{path}, {change.description}',
            control,
            result,
            {file_witness_id(path, change.source.encode())},
            replay_problem(altered, trajectory),
        )
        for (path, change, altered), (trajectory, result) in zip(changed, played, strict=True)
    ]
    return mutation_verdict('episode', runner.backend, replays, unknown)
