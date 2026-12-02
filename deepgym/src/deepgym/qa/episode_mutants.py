"""Witness and mutate the implementations written by a multi-turn coding reference."""

import ast
from collections.abc import Sequence
from pathlib import PurePosixPath

from deepgym.core import DeepGym
from deepgym.models import MultiTurnEnvironment, RunResult
from deepgym.qa.checks import replay_episode, replay_problem, solved
from deepgym.qa.file_changes import file_changes
from deepgym.qa.mutants import mutants, mutation_runner
from deepgym.qa.patch_mutants import ImplementationReplay, mutation_verdict
from deepgym.qa.patch_reference import reference_execution
from deepgym.qa.report import MUTANTS_CHECK, QACheck
from deepgym.solution_runtime import file_witness_id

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


def _written_implementations(env: MultiTurnEnvironment) -> dict[str, int]:
    """The final write index for each changed file, or raise if its bytes can't be pinned."""
    writes: dict[str, int] = {}
    actions = env.reference_actions or []
    for index, action in enumerate(actions):
        if action.action_type == 'done':
            break
        if action.action_type in ('wait', 'screenshot'):
            continue
        if action.action_type != 'write_file' or action.path is None:
            raise ValueError(f'Cannot establish the code written by {action.action_type} action')
        writes[str(PurePosixPath(action.path))] = index
    changed = {p: i for p, i in writes.items() if actions[i].content != env.files.get(p)}
    if not changed:
        raise ValueError('No changed implementation in the reference writes')
    for path in changed:
        if PurePosixPath(path).suffix.lower() != '.py':
            raise ValueError(f'{path}: unsupported file type for execution and mutation checks')
    return changed


def episode_code_checks(
    env: MultiTurnEnvironment,
    dg: DeepGym,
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


def _session_runner(dg: DeepGym) -> DeepGym | QACheck:
    """A confined single-turn judge does not confine a multi-turn local session."""
    if dg.backend == 'local':
        return QACheck(
            name=MUTANTS_CHECK,
            status='inconclusive',
            details='Local session actions and the verifier run on the host. '
            'Use an offline disposable sandbox for both grading and mutation replays.',
        )
    return mutation_runner(dg, MUTANTS_CHECK, same_judge=True)


def _mutation_check(
    env: MultiTurnEnvironment, dg: DeepGym, writes: dict[str, int], control: RunResult
) -> QACheck:
    if not solved(control):
        return QACheck(name=MUTANTS_CHECK, status='inconclusive', details='Reference did not solve')
    runner = _session_runner(dg)
    if isinstance(runner, QACheck):
        return runner
    actions = env.reference_actions or []
    replays = []
    unknown = []
    for path, index in writes.items():
        original = actions[index]
        changes = mutants(original.content, changed_from=env.files.get(path, ''))
        if not changes:
            unknown.append(f'{path}: no supported implementation mutations')
        for change in changes:
            altered = actions.copy()
            altered[index] = original.model_copy(update={'content': change.source})
            trajectory, result = replay_episode(env, altered, runner)
            replays.append(
                ImplementationReplay(
                    f'{path}, {change.description}',
                    control,
                    result,
                    {file_witness_id(path, change.source.encode())},
                    replay_problem(altered, trajectory),
                )
            )
    return mutation_verdict('episode', replays, unknown)
